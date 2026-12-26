"""Bloom 100M pretraining with full resume across sessions.

Single GPU:   python -m bloom.pretrain.train --config ... --tokenizer ... --data ... --out ...
Both T4s:     torchrun --nproc_per_node 2 -m bloom.pretrain.train ...   (same flags)

Resume: run the same command with the same --out (or --resume DIR pointing at a previous
session's checkpoints folder). Weights, AdamW, grad scaler, global step, token counts and the
data cursors are restored, and the LR schedule is a function of the global step, so nothing
restarts. No network access and no uploads happen here.
"""
import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import Bloom, init_weights, load_config, browser_problems, param_count
from .data import MixtureLoader, val_windows
from .schedule import lr_at, can_extend, decay_start_step
from .integrity import sha256_file
from .telemetry import Telemetry, add_arguments

FIXED_KEYS = ("config_sha256", "tokenizer_sha256", "manifest_sha256", "seed", "global_seqs",
              "context", "peak_lr", "warmup_steps", "decay_frac", "final_frac", "weight_decay")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--data", required=True, help="folder with manifest.json and shards")
    p.add_argument("--out", required=True)
    p.add_argument("--resume", default=None, help="checkpoints folder of a previous session")
    p.add_argument("--allow-data-switch", action="store_true",
                   help="allow resuming onto a different data manifest; resets data cursors while preserving model, optimizer, scaler, RNG, and global step")
    p.add_argument("--total-tokens", type=float, default=2e9)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--peak-lr", type=float, default=6e-4)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--decay-frac", type=float, default=0.15)
    p.add_argument("--final-frac", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1003)
    p.add_argument("--device", default=None)
    p.add_argument("--time-budget-s", type=float, default=11 * 3600, help="training seconds this session")
    p.add_argument("--deadline-unix", type=float, default=None,
                   help="wall-clock time (time.time()) by which training must have stopped")
    p.add_argument("--max-steps-this-session", type=int, default=None)
    p.add_argument("--ckpt-every-s", type=float, default=1800)
    p.add_argument("--ckpt-every-steps", type=int, default=1000)
    p.add_argument("--eval-every-steps", type=int, default=1000)
    p.add_argument("--eval-windows", type=int, default=64, help="per source")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--keep-checkpoints", type=int, default=2)
    p.add_argument("--deterministic", action="store_true")
    add_arguments(p)
    return p.parse_args(argv)


def _dist():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return 0, 1, 0
    import torch.distributed as dist
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    return dist.get_rank(), world, int(os.environ.get("LOCAL_RANK", "0"))


def rng_state():
    """Every RNG this process owns (python, numpy, torch CPU, current CUDA device)."""
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        st["cuda"] = torch.cuda.get_rng_state()
    return st


def set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state(st["cuda"])


def gather_rng(world):
    """List of every rank's RNG state (same on all ranks; only rank 0 writes it)."""
    mine = rng_state()
    if world == 1:
        return [mine]
    import torch.distributed as dist
    allst = [None] * world
    dist.all_gather_object(allst, mine)
    return allst


def save_checkpoint(ckpt_root, model, opt, scaler, state, keep, rng=None):
    from safetensors.torch import save_file
    ckpt_root = Path(ckpt_root)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    name = f"step-{state['step']:07d}"
    tmp = ckpt_root / (name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    weights = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    save_file(weights, str(tmp / "model.safetensors"), metadata={"format": "pt"})
    torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": state["step"]},
               tmp / "optimizer.pt")
    torch.save(rng if rng is not None else [rng_state()], tmp / "rng.pt")
    state = dict(state, weights_sha256=sha256_file(tmp / "model.safetensors"),
                 optimizer_sha256=sha256_file(tmp / "optimizer.pt"), rng_sha256=sha256_file(tmp / "rng.pt"),
                 rng_ranks=len(rng) if rng is not None else 1)
    (tmp / "state.json").write_text(json.dumps(state, indent=2, sort_keys=True))
    final = ckpt_root / name
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    ptr = ckpt_root / "latest.json.tmp"
    ptr.write_text(json.dumps({"checkpoint": name, "step": state["step"]}))
    os.replace(ptr, ckpt_root / "latest.json")
    done = sorted(d for d in ckpt_root.iterdir() if d.is_dir() and d.name.startswith("step-") and not d.name.endswith(".tmp"))
    for old in done[:-keep]:
        shutil.rmtree(old)
    return final


def find_latest(ckpt_root):
    ptr = Path(ckpt_root) / "latest.json"
    if not ptr.is_file():
        return None
    d = Path(ckpt_root) / json.loads(ptr.read_text())["checkpoint"]
    return d if (d / "state.json").is_file() else None


def load_checkpoint(d, model, opt, scaler, device, rank=0, world=1):
    from safetensors.torch import load_file
    state = json.loads((Path(d) / "state.json").read_text())
    if sha256_file(Path(d) / "model.safetensors") != state["weights_sha256"]:
        raise RuntimeError("checkpoint weights hash mismatch")
    if sha256_file(Path(d) / "optimizer.pt") != state["optimizer_sha256"]:
        raise RuntimeError("checkpoint optimizer hash mismatch")
    model.load_state_dict(load_file(str(Path(d) / "model.safetensors")), strict=True)
    model.head.weight = model.tokens.weight            # keep the tie after loading
    o = torch.load(Path(d) / "optimizer.pt", map_location="cpu", weights_only=False)
    if o["step"] != state["step"]:
        raise RuntimeError("optimizer step mismatch")
    opt.load_state_dict(o["opt"])
    for st in opt.state.values():
        for k, v in st.items():
            if torch.is_tensor(v) and k != "step":
                st[k] = v.to(device)
    scaler.load_state_dict(o["scaler"])
    rng_file = Path(d) / "rng.pt"
    if rng_file.is_file():
        if sha256_file(rng_file) != state.get("rng_sha256"):
            raise RuntimeError("checkpoint rng hash mismatch")
        rngs = torch.load(rng_file, map_location="cpu", weights_only=False)
        # Same world size: each rank gets its own streams back. Otherwise rank 0's (training draws no
        # random numbers today; this only matters if dropout or sampling is added later).
        set_rng_state(rngs[rank] if len(rngs) == world else rngs[0])
    return state


@torch.no_grad()
def evaluate(model, windows, device, use_amp, batch=8):
    model.eval()
    out, tot_loss, tot_tok, tot_bits, tot_bytes = {}, 0.0, 0, 0.0, 0.0
    for name, (arr, bytes_per_token) in windows.items():
        s, n = 0.0, 0
        for i in range(0, len(arr), batch):
            chunk = torch.from_numpy(arr[i:i + batch]).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(chunk[:, :-1])
            s += F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten(), reduction="sum").item()
            n += chunk[:, 1:].numel()
        loss = s / n
        bpb = loss / math.log(2) / bytes_per_token
        out[name] = {"loss": loss, "bits_per_byte": bpb, "tokens": n}
        tot_loss += s; tot_tok += n; tot_bits += s / math.log(2); tot_bytes += n * bytes_per_token
    model.train()
    out["_all"] = {"loss": tot_loss / max(1, tot_tok), "bits_per_byte": tot_bits / max(1, tot_bytes), "tokens": tot_tok}
    return out


def main(argv=None):
    a = parse_args(argv)
    rank, world, local_rank = _dist()
    if a.device:
        device = a.device
    else:
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    use_amp = device.startswith("cuda")
    if a.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
    is_main = rank == 0
    say = (lambda *x: print(*x, flush=True)) if is_main else (lambda *x: None)

    cfg = load_config(a.config)
    problems = browser_problems(cfg)
    if problems:
        raise SystemExit("config would not run in the browser: " + "; ".join(problems))
    tok_sha = sha256_file(a.tokenizer)
    tok_json = json.loads(Path(a.tokenizer).read_text())
    if len(tok_json["model"]["vocab"]) != cfg.vocab_size:
        raise SystemExit("tokenizer vocab size does not match config")
    manifest = json.loads((Path(a.data) / "manifest.json").read_text())
    if manifest["tokenizer_sha256"] != tok_sha:
        raise SystemExit("shards were built with a different tokenizer")

    global_seqs = a.micro_batch * a.grad_accum * world
    tokens_per_step = global_seqs * cfg.context
    total_steps = math.ceil(a.total_tokens / tokens_per_step)
    settings = {"config_sha256": sha256_file(a.config), "tokenizer_sha256": tok_sha,
                "manifest_sha256": sha256_file(Path(a.data) / "manifest.json"), "seed": a.seed,
                "global_seqs": global_seqs, "context": cfg.context, "peak_lr": a.peak_lr,
                "warmup_steps": a.warmup_steps, "decay_frac": a.decay_frac, "final_frac": a.final_frac,
                "weight_decay": a.weight_decay, "total_steps": total_steps}

    torch.manual_seed(a.seed)
    model = init_weights(Bloom(cfg), a.seed).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != param_count(cfg):
        raise SystemExit(f"parameter count {n_params} != browser formula {param_count(cfg)}")
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.peak_lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loader = MixtureLoader(a.data, cfg.context, a.seed, global_seqs, rank=rank, world=world)

    out = Path(a.out)
    ckpt_root = out / "checkpoints"
    step, tokens_seen, skipped, best, data_switches = 0, 0, 0, None, []
    resume_dir = find_latest(a.resume) if a.resume else find_latest(ckpt_root)
    if a.resume and resume_dir is None:
        raise SystemExit("--resume given but no checkpoint found there")
    if resume_dir is not None:
        st = load_checkpoint(resume_dir, model, opt, scaler, device, rank, world)
        old = st["settings"]
        data_switches = list(st.get("data_switches", []))
        diff = [k for k in FIXED_KEYS if old.get(k) != settings[k]]
        switched_data = False
        if a.allow_data_switch and "manifest_sha256" in diff:
            diff.remove("manifest_sha256")
            switched_data = True
        if diff:
            raise SystemExit(f"cannot resume: settings changed {diff}")
        if settings["total_steps"] != old["total_steps"]:
            if not can_extend(st["step"], old["total_steps"], settings["total_steps"], a.decay_frac):
                say(f"keeping total_steps={old['total_steps']} (can only extend before decay starts)")
                settings["total_steps"] = old["total_steps"]
        total_steps = settings["total_steps"]
        if switched_data:
            data_switches.append({
                "at_step": st["step"],
                "at_tokens_seen": st["tokens_seen"],
                "from_manifest_sha256": old.get("manifest_sha256"),
                "to_manifest_sha256": settings["manifest_sha256"],
            })
            say(f"data switch at step {st['step']:,}: {str(old.get('manifest_sha256', ''))[:12]} -> "
                f"{settings['manifest_sha256'][:12]} (data cursors reset)")
        else:
            loader.load_state(st["data"])
        step, tokens_seen, skipped, best = st["step"], st["tokens_seen"], st["skipped_steps"], st.get("best")
        say(f"resumed from {resume_dir} at step {step:,} ({tokens_seen:,} tokens)")
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        train_model = DDP(model, device_ids=[local_rank] if use_amp else None)
    else:
        train_model = model

    say(f"params {n_params:,} | world {world} | tokens/step {tokens_per_step:,} | "
        f"total steps {total_steps:,} | decay starts {decay_start_step(total_steps, a.decay_frac):,} | device {device}")
    windows = val_windows(a.data, cfg.context, a.eval_windows) if is_main else None
    out.mkdir(parents=True, exist_ok=True)
    session = {"started_step": step, "events": []}

    def make_state(val=None):
        st = {"step": step, "tokens_seen": tokens_seen, "skipped_steps": skipped, "settings": settings,
              "data": loader.state(), "best": best, "params": n_params, "last_val": val,
              "world": world, "lr": lr_at(step, total_steps, a.peak_lr, a.warmup_steps, a.decay_frac, a.final_frac)}
        if data_switches:
            st["data_switches"] = data_switches
        return st

    def barrier():
        if world > 1:
            import torch.distributed as dist
            dist.barrier()

    t0 = time.monotonic(); last_ckpt = t0; session_steps = 0; last_log = t0; last_hb = t0
    hb_interval = (a.telemetry_heartbeat_s if a.telemetry_heartbeat_s is not None else
                   (a.telemetry_push_interval_s if getattr(a, "telemetry_github_repo", None) else None))
    stop_reason = "finished"
    telemetry = Telemetry.create(a, out=out, start_step=step, start_tokens=tokens_seen,
                                 target_step=total_steps, tokens_per_step=tokens_per_step,
                                 corpus_tokens=manifest.get("train_tokens_total"), parameters=n_params,
                                 architecture=vars(cfg), t0=t0) if is_main and a.telemetry else None
    def emit(event, **details):
        if telemetry is not None:
            telemetry.emit(event, step=step, tokens_seen=tokens_seen, skipped_steps=skipped, **details)

    emit("run_started")
    non_finite_failure = False
    if a.deadline_unix is not None:
        say(f"deadline in {(a.deadline_unix - time.time()) / 3600:.2f} h; training budget {a.time_budget_s / 3600:.2f} h")
    try:
        model.train()
        while step < total_steps:
            elapsed = time.monotonic() - t0
            per_step = elapsed / session_steps if session_steps else 0.0
            margin = 2 * per_step + 120          # one more step + a checkpoint save must still fit
            stop, stop_reason = False, "finished"
            if elapsed + per_step > a.time_budget_s:
                stop, stop_reason = True, "time budget"
            elif a.deadline_unix is not None and time.time() + margin > a.deadline_unix:
                stop, stop_reason = True, "deadline"
            elif a.max_steps_this_session is not None and session_steps >= a.max_steps_this_session:
                stop, stop_reason = True, "max steps"
            if world > 1:
                import torch.distributed as dist
                flag = torch.tensor([1.0 if stop else 0.0], device=device)
                dist.all_reduce(flag)
                stop = flag.item() > 0
            if stop:
                break
            lr = lr_at(step, total_steps, a.peak_lr, a.warmup_steps, a.decay_frac, a.final_frac)
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = loader.batch(step)
            x = torch.from_numpy(x).to(device); y = torch.from_numpy(y).to(device)
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for m in range(a.grad_accum):
                xs, ys = x[m * a.micro_batch:(m + 1) * a.micro_batch], y[m * a.micro_batch:(m + 1) * a.micro_batch]
                sync = (m == a.grad_accum - 1) or world == 1
                ctx = train_model.no_sync() if (world > 1 and not sync) else _null()
                with ctx:
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                        logits = train_model(xs)
                    loss = F.cross_entropy(logits.float().flatten(0, 1), ys.flatten()) / a.grad_accum
                    if not use_amp and not torch.isfinite(loss):
                        non_finite_failure = True
                        raise RuntimeError(f"non-finite loss at step {step}")
                    scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if use_amp and scaler.get_scale() < before:
                skipped += 1
            step += 1; session_steps += 1; tokens_seen += tokens_per_step
            if step % a.log_every == 0 or step == 1:
                now = time.monotonic()
                say(f"step {step:,}/{total_steps:,} | loss {loss_sum:.4f} | lr {lr:.2e} | gnorm {float(gnorm):.2f} | "
                    f"tokens {tokens_seen:,} | {now - t0:.0f}s | skipped {skipped}")
                last_log = now
                last_hb = now
                emit("heartbeat", loss=loss_sum, lr=lr, grad_norm=float(gnorm))
            elif telemetry is not None and hb_interval is not None and hb_interval > 0:
                now = time.monotonic()
                if now - last_hb >= hb_interval:
                    last_hb = now
                    emit("heartbeat", loss=loss_sum, lr=lr, grad_norm=float(gnorm))
            val = None
            if is_main and (step % a.eval_every_steps == 0 or step == total_steps):
                val = evaluate(model, windows, device, use_amp)
                say("val " + json.dumps({k: round(v["bits_per_byte"], 4) for k, v in val.items()}))
                emit("validation", val=val, loss=loss_sum, lr=lr, grad_norm=float(gnorm))
                if best is None or val["_all"]["bits_per_byte"] < best["bits_per_byte"]:
                    best = {"step": step, "bits_per_byte": val["_all"]["bits_per_byte"], "loss": val["_all"]["loss"]}
            want_ckpt = (step % a.ckpt_every_steps == 0 or time.monotonic() - last_ckpt > a.ckpt_every_s)
            if world > 1:
                import torch.distributed as dist
                f = torch.tensor([1.0 if want_ckpt else 0.0], device=device); dist.all_reduce(f); want_ckpt = f.item() > 0
            if want_ckpt:
                rngs = gather_rng(world)
                if is_main:
                    save_checkpoint(ckpt_root, model, opt, scaler, make_state(val), a.keep_checkpoints, rngs)
                    say(f"checkpoint step {step:,}")
                    emit("checkpoint_local")
                barrier(); last_ckpt = time.monotonic()
        final_val = None
        rngs = gather_rng(world)
        if is_main:
            final_val = evaluate(model, windows, device, use_amp)
            emit("validation", val=final_val)
            if best is None or final_val["_all"]["bits_per_byte"] < best["bits_per_byte"]:
                best = {"step": step, "bits_per_byte": final_val["_all"]["bits_per_byte"], "loss": final_val["_all"]["loss"]}
            save_checkpoint(ckpt_root, model, opt, scaler, make_state(final_val), a.keep_checkpoints, rngs)
            emit("checkpoint_local")
            session.update({"ended_step": step, "tokens_seen": tokens_seen, "seconds": time.monotonic() - t0,
                            "tokens_per_second_this_session": (session_steps * tokens_per_step) / max(1e-9, time.monotonic() - t0),
                            "finished": step >= total_steps, "final_val": final_val, "best": best,
                            "skipped_steps": skipped, "stop_reason": stop_reason, "world": world,
                            "lr_at_stop": make_state()["lr"]})
            (out / f"session-{session['started_step']:07d}-{step:07d}.json").write_text(json.dumps(session, indent=2))
            say(f"session done at step {step:,}/{total_steps:,}; stopped by {stop_reason}; finished={step >= total_steps}")
            emit("run_completed", finished=step >= total_steps, stop_reason=stop_reason)
    except BaseException as exc:
        emit("run_failed", failure=("non_finite_loss" if non_finite_failure else
                                    "interrupted" if isinstance(exc, KeyboardInterrupt) else "trainer_exception"))
        raise
    finally:
        if telemetry is not None:
            telemetry.close()
    barrier()
    if world > 1:
        import torch.distributed as dist
        dist.destroy_process_group()
    return {"step": step, "final_val": final_val}


class _null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


if __name__ == "__main__":
    main()
