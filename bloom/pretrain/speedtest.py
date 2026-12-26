"""Throughput / memory / loss sanity test for Bloom 100M. Uploads nothing, saves nothing.

1 GPU:   python -m bloom.pretrain.speedtest --data DIR --tokenizer DIR/tokenizer.json
2 GPUs:  torchrun --nproc_per_node 2 -m bloom.pretrain.speedtest --data ... (same flags)

Uses the real trainer pieces (model, AdamW, fp16 GradScaler, mixture loader, DDP) and times
optimizer steps after a few warmup steps. Prints one 'SPEEDTEST ...' line per run and appends
a JSON record to --report.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from .model import Bloom, init_weights, load_config, param_count
from .data import MixtureLoader
from .schedule import lr_at


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "bloom-0.3-100m.json"))
    p.add_argument("--data", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=8, help="per GPU; global batch = micro*accum*world")
    p.add_argument("--global-seqs", type=int, default=64, help="keep the global batch fixed across 1 vs 2 GPUs")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--warmup-steps-untimed", type=int, default=5)
    p.add_argument("--max-seconds", type=float, default=420)
    p.add_argument("--peak-lr", type=float, default=6e-4)
    p.add_argument("--report", default="speedtest.jsonl")
    p.add_argument("--label", default=None)
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0")); local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        import torch.distributed as dist
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    device = a.device or (f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        torch.cuda.set_device(device); torch.cuda.reset_peak_memory_stats(device)
    amp = device.startswith("cuda")
    cfg = load_config(a.config)
    tok_vocab = len(json.load(open(a.tokenizer))["model"]["vocab"])
    assert tok_vocab == cfg.vocab_size, "tokenizer/config vocab mismatch"
    accum = a.global_seqs // (a.micro_batch * world)
    if accum * a.micro_batch * world != a.global_seqs:
        raise SystemExit("global-seqs must be divisible by micro-batch * world")
    model = init_weights(Bloom(cfg), 1003).to(device)
    assert sum(p.numel() for p in model.parameters()) == param_count(cfg)
    decay = [q for q in model.parameters() if q.dim() >= 2]; nodecay = [q for q in model.parameters() if q.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.peak_lr, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loader = MixtureLoader(a.data, cfg.context, 1003, a.global_seqs, rank=rank, world=world)
    net = model
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        net = DDP(model, device_ids=[local] if amp else None)
    losses, t_start, timed_steps, skipped = [], None, 0, 0
    tokens_per_step = a.global_seqs * cfg.context
    t0 = time.monotonic()
    for step in range(a.steps):
        if step == a.warmup_steps_untimed:
            if amp: torch.cuda.synchronize()
            t_start = time.monotonic()
        lr = lr_at(step, 10_000, a.peak_lr, 20)
        for g in opt.param_groups: g["lr"] = lr
        x, y = loader.batch(step)
        x = torch.from_numpy(x).to(device); y = torch.from_numpy(y).to(device)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for m in range(accum):
            xs, ys = x[m * a.micro_batch:(m + 1) * a.micro_batch], y[m * a.micro_batch:(m + 1) * a.micro_batch]
            ctx = net.no_sync() if (world > 1 and m < accum - 1) else _null()
            with ctx:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    logits = net(xs)
                loss = F.cross_entropy(logits.float().flatten(0, 1), ys.flatten()) / accum
                scaler.scale(loss).backward()
            tot += loss.item()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        before = scaler.get_scale(); scaler.step(opt); scaler.update()
        if amp and scaler.get_scale() < before: skipped += 1
        losses.append(tot)
        if t_start is not None: timed_steps += 1
        if rank == 0 and (step % 10 == 0 or step == a.steps - 1):
            print(f"  step {step} loss {tot:.4f} lr {lr:.2e} {time.monotonic() - t0:.0f}s", flush=True)
        stop = t_start is not None and time.monotonic() - t_start > a.max_seconds
        if world > 1:
            import torch.distributed as dist
            f = torch.tensor([1.0 if stop else 0.0], device=device); dist.all_reduce(f); stop = f.item() > 0
        if stop:
            break
    if amp: torch.cuda.synchronize()
    secs = time.monotonic() - t_start if t_start else float("nan")
    mem = torch.cuda.max_memory_allocated(device) / 2**30 if amp else float("nan")
    if world > 1:
        import torch.distributed as dist
        m = torch.tensor([mem if amp else 0.0], device=device); dist.all_reduce(m, op=dist.ReduceOp.MAX); mem = m.item() if amp else mem
    rec = {"label": a.label or f"{world}x{'GPU' if amp else 'CPU'}", "world": world, "device": device,
           "gpu": torch.cuda.get_device_name(device) if amp else None, "micro_batch": a.micro_batch,
           "grad_accum": accum, "tokens_per_step": tokens_per_step, "timed_steps": timed_steps,
           "seconds": secs, "tokens_per_second": tokens_per_step * timed_steps / secs if timed_steps else None,
           "seconds_per_step": secs / timed_steps if timed_steps else None, "peak_mem_gb_per_gpu": mem,
           "loss_first": losses[0], "loss_last5": sum(losses[-5:]) / len(losses[-5:]), "skipped_steps": skipped,
           "ln_vocab": math.log(cfg.vocab_size), "params": param_count(cfg)}
    if rank == 0:
        with open(a.report, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"SPEEDTEST {rec['label']}: {rec['tokens_per_second']:,.0f} tok/s | {rec['seconds_per_step']:.2f} s/step "
              f"({tokens_per_step:,} tok/step, micro {a.micro_batch} x accum {accum} x {world}) | peak mem "
              f"{mem:.2f} GB/GPU | loss {rec['loss_first']:.3f} -> {rec['loss_last5']:.3f} | fp16 skipped {skipped}",
              flush=True)
    if world > 1:
        import torch.distributed as dist
        dist.destroy_process_group()
    return rec


def summarize(report, total_tokens=2e9, session_hours=11.0):
    """Final lines for the notebook, from the JSON records."""
    recs = [json.loads(l) for l in open(report) if l.strip()]
    one = next((r for r in recs if r["world"] == 1), None)
    two = next((r for r in recs if r["world"] == 2), None)
    lines = []
    for r in recs:
        ok = abs(r["loss_first"] - r["ln_vocab"]) < 0.7 and r["loss_last5"] < r["loss_first"] - 0.5
        lines.append(f"LOSS SANITY {r['label']}: start {r['loss_first']:.3f} (ln V = {r['ln_vocab']:.3f}), "
                     f"last-5 mean {r['loss_last5']:.3f} -> {'OK' if ok else 'CHECK'}")
    if one and two and one["tokens_per_second"] and two["tokens_per_second"]:
        lines.append(f"SCALING: 2 GPUs / 1 GPU = {two['tokens_per_second'] / one['tokens_per_second']:.2f}x")
    for r in (one, two):
        if r and r["tokens_per_second"]:
            h = total_tokens / r["tokens_per_second"] / 3600
            lines.append(f"ESTIMATE {r['label']}: {total_tokens / 1e9:.1f}B tokens = {h:.1f} GPU-session hours "
                         f"= {math.ceil(h / session_hours)} sessions of {session_hours:.0f} h (training only)")
    return lines


class _null:
    def __enter__(self): return self
    def __exit__(self, *x): return False


if __name__ == "__main__":
    main()
