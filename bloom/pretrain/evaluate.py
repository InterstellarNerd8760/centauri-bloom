"""End-of-session evals for a Bloom 100M checkpoint (single process; GPU if there is one).

- val bits-per-byte per source on the fixed val windows of the shards (same windows every session)
- the repo's locked arithmetic eval (datasets/rft-eval-v1/locked-eval.json; its pairs were
  excluded from the generated arithmetic). A base model is scored two ways, greedy:
    plain: "<question>\\n" (the format of our arithmetic text); answer = the first line if it is
           a number, else the number after "the answer is"
    chat:  the repo's "User: ...\\nAssistant:" template, last number in the reply, like bloom/rft.py
- a few short seeded sample generations
Writes a JSON report and prints EVAL lines. Nothing is uploaded.
"""
import argparse
import json
import math
import re
from pathlib import Path

import torch

from .model import Bloom, load_config
from .data import val_windows
from .arithmetic import LOCKED_EVAL
from .train import find_latest, evaluate

CHAT = "User: {prompt}\nAssistant:"
_NUM = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
SAMPLE_PROMPTS = ("The capital of France is", "Question: Why is the sky blue?\n\nAnswer:",
                  "Photosynthesis is the process", "Once upon a time")


def _canon(raw):
    try:
        v = float(raw.replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    return str(int(v)) if v.is_integer() else format(v, ".10g")


def parse_plain(text):
    lines = text.strip().split("\n")
    first = lines[0].strip().rstrip(".") if lines else ""
    if re.fullmatch(_NUM.pattern, first):
        return _canon(first)
    m = re.search(r"the answer is\s*(" + _NUM.pattern + ")", text, re.I)
    return _canon(m.group(1)) if m else None


def parse_chat(text):
    text = text.split("\nUser:")[0]
    nums = list(_NUM.finditer(text))
    return _canon(nums[-1].group(0)) if nums else None


@torch.no_grad()
def generate(model, ids, context, max_new, eot=0, temperature=0.0, top_k=40, gen=None, stop_blank_line=False,
             decode=None):
    device = next(model.parameters()).device
    x = torch.tensor([ids[-(context - 1):] or [eot]], device=device)
    out = []
    use_amp = device.type == "cuda"
    for _ in range(max_new):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x[:, -context:])[0, -1].float()
        if temperature <= 0:
            t = int(logits.argmax())
        else:
            v, i = torch.topk(logits / temperature, top_k)
            t = int(i[torch.multinomial(torch.softmax(v, -1), 1, generator=gen)])
        if t == eot:
            break
        out.append(t)
        x = torch.cat([x, torch.tensor([[t]], device=device)], 1)
        if stop_blank_line and decode is not None and len(out) % 4 == 0 and "\n\n" in decode(out):
            break
    return out


def arithmetic_eval(model, tok, context, items, max_new=48):
    rows, dec = [], (lambda ids: tok.decode(ids))
    for it in items:
        if it.get("task") != "exact-number":
            continue
        r = {"id": it["id"], "prompt": it["prompt"], "answer": str(it["answer"])}
        p = generate(model, tok.encode(it["prompt"] + "\n").ids, context, max_new, stop_blank_line=True, decode=dec)
        r["plain_text"] = dec(p); r["plain_parsed"] = parse_plain(r["plain_text"])
        c = generate(model, tok.encode(CHAT.format(prompt=it["prompt"])).ids, context, max_new,
                     stop_blank_line=True, decode=dec)
        r["chat_text"] = dec(c); r["chat_parsed"] = parse_chat(r["chat_text"])
        r["plain_exact"] = r["plain_parsed"] == _canon(r["answer"])
        r["chat_exact"] = r["chat_parsed"] == _canon(r["answer"])
        rows.append(r)
    n = max(1, len(rows))
    return {"n": len(rows), "plain_exact": sum(r["plain_exact"] for r in rows) / n,
            "chat_exact": sum(r["chat_exact"] for r in rows) / n, "rows": rows}


def run(checkpoint, config, tokenizer, data, out, windows=256, device=None, locked=None, max_items=None,
        sample_tokens=60, seed=1003):
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = Path(checkpoint)
    if not (ck / "state.json").is_file():
        ck = find_latest(ck)
        if ck is None:
            raise SystemExit("no checkpoint found at " + str(checkpoint))
    state = json.loads((ck / "state.json").read_text())
    cfg = load_config(config)
    model = Bloom(cfg)
    model.load_state_dict(load_file(str(ck / "model.safetensors")), strict=True)
    model.head.weight = model.tokens.weight
    model.to(device).eval()
    tok = Tokenizer.from_file(str(tokenizer))
    rep = {"checkpoint": str(ck), "step": state["step"], "tokens_seen": state["tokens_seen"],
           "total_steps": state["settings"]["total_steps"]}
    val = evaluate(model, val_windows(data, cfg.context, windows), device, device.startswith("cuda"))
    rep["val"] = val
    eval_set = json.loads(Path(locked or LOCKED_EVAL).read_text())
    items = eval_set["items"][:max_items] if max_items else eval_set["items"]
    rep["locked_eval_sha256"] = eval_set.get("sha256")
    rep["arithmetic"] = arithmetic_eval(model, tok, cfg.context, items)
    gen = torch.Generator(device=device).manual_seed(seed)
    rep["samples"] = [{"prompt": p, "text": tok.decode(generate(model, tok.encode(p).ids, cfg.context, sample_tokens,
                                                                 temperature=0.8, gen=gen))}
                      for p in SAMPLE_PROMPTS]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep, indent=2))
    return rep


def lines(rep):
    a = rep["arithmetic"]
    out = [f"EVAL step {rep['step']:,}/{rep['total_steps']:,} | tokens seen {rep['tokens_seen']:,}"]
    for k, v in rep["val"].items():
        if k != "_all":
            out.append(f"EVAL val bpb {k:<14} {v['bits_per_byte']:.4f}  (loss {v['loss']:.4f})")
    out.append(f"EVAL val bpb ALL            {rep['val']['_all']['bits_per_byte']:.4f}  (loss {rep['val']['_all']['loss']:.4f})")
    out.append(f"EVAL locked arithmetic: plain {a['plain_exact']:.1%} | chat {a['chat_exact']:.1%} | n={a['n']}")
    t = next((r for r in a["rows"] if r["prompt"] == "What is 12 times 5?"), None)
    if t:
        out.append(f"EVAL 12 x 5 -> plain {t['plain_text'].strip()[:60]!r}")
    for s in rep["samples"][:2]:
        out.append(f"SAMPLE {s['prompt']!r} -> {(s['text'][:200])!r}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="a step-XXXXXXX folder or a checkpoints folder")
    p.add_argument("--config", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--windows", type=int, default=256, help="val windows per source")
    p.add_argument("--device", default=None)
    p.add_argument("--locked-eval", default=None)
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--sample-tokens", type=int, default=60)
    a = p.parse_args()
    rep = run(a.checkpoint, a.config, a.tokenizer, a.data, a.out, a.windows, a.device, a.locked_eval,
              a.max_items, a.sample_tokens)
    for line in lines(rep):
        print(line, flush=True)
