"""Matched positive/negative arithmetic probes on a pinned local Bloom checkpoint."""
import argparse
import hashlib
import json
import platform
import re
import resource
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from bloom.fastgen import generate_batch
from bloom.model import Bloom, Config
from bloom.rft import CHAT_TEMPLATE, LOCKED_EVAL_SEED, load_locked_eval, numbers_match, normalize_prompt, parse_final_number


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_probes():
    """Twelve sign-matched pairs, each evaluated with and without a format instruction."""
    pairs = []
    for a, b in ((149, 67), (183, 94), (257, 128), (319, 176)):
        pairs.append(("subtract", f"What is {a} minus {b}?", f"What is {b} minus {a}?", a - b))
    for a, b in ((41, 18), (73, 29), (106, 58), (135, 72)):
        pairs.append(("signed-add", f"What is {a} plus negative {b}?",
                      f"What is negative {a} plus {b}?", a - b))
    for a, b in ((23, 14), (44, 19), (62, 27), (81, 36)):
        pairs.append(("net-change", f"A balance starts at zero, increases by {a}, then decreases by {b}. What is the final balance?",
                      f"A balance starts at zero, decreases by {a}, then increases by {b}. What is the final balance?", a - b))
    rows = []
    for i, (family, positive, negative, magnitude) in enumerate(pairs, 1):
        for sign, prompt, answer in (("positive", positive, magnitude), ("negative", negative, -magnitude)):
            for mode, suffix in (("neutral", ""), ("integer-only", " Reply with only the signed integer.")):
                rows.append({"id": f"{i:02d}-{sign}-{mode}", "family": family, "sign": sign,
                             "mode": mode, "prompt": prompt + suffix, "answer": str(answer)})
    return rows


def run(checkpoint, revision, expected_sha, max_new=96, threads=4):
    checkpoint = Path(checkpoint)
    files = {name: checkpoint / name for name in ("config.json", "tokenizer.json", "model.safetensors")}
    hashes = {name: sha256_file(path) for name, path in files.items()}
    if hashes["model.safetensors"] != expected_sha:
        raise ValueError("weights hash mismatch")
    raw = json.loads(files["config.json"].read_text())
    cfg = Config(**{key: raw[key] for key in ("vocab_size", "context", "width", "heads", "layers")})
    torch.set_num_threads(threads)
    torch.manual_seed(LOCKED_EVAL_SEED)
    model = Bloom(cfg)
    model.load_state_dict(load_file(str(files["model.safetensors"]), device="cpu"), strict=True)
    model.eval()
    tok = Tokenizer.from_file(str(files["tokenizer.json"]))
    eot = tok.token_to_id("<|endoftext|>")
    if eot != 0 or tok.get_vocab_size() != cfg.vocab_size:
        raise ValueError("tokenizer incompatible with model")
    locked = load_locked_eval()
    items = build_probes()
    locked_norms = {normalize_prompt(item["prompt"]) for item in locked["items"]}
    if any(normalize_prompt(item["prompt"]) in locked_norms for item in items):
        raise ValueError("probe overlaps the locked evaluation prompt set")
    prefixes = [tok.encode(CHAT_TEMPLATE.format(prompt=item["prompt"])).ids for item in items]
    started = time.perf_counter()
    output = generate_batch(model, prefixes, n=1, max_new=max_new, temperature=0, eot=eot,
                            device="cpu", max_rows=16, seed=LOCKED_EVAL_SEED)
    seconds = time.perf_counter() - started
    rows = []
    for item, group in zip(items, output, strict=True):
        result = group[0]
        text = tok.decode([i for i in result["ids"] if i != eot]).strip()
        rows.append({**item, "text": text, "parsed": parse_final_number(text),
                     "exact": numbers_match(text, item["answer"]),
                     "strict_integer": bool(re.fullmatch(r"[+-]?\d+", text)) and int(text) == int(item["answer"]),
                     "sign_only_error": parse_final_number(text) == str(-int(item["answer"])),
                     "ended": result["ended"], "generated_tokens": len(result["ids"])})
    n = len(rows)
    groups = {}
    for row in rows:
        group = groups.setdefault(row["mode"] + ":" + row["sign"], {"n": 0, "exact": 0, "strict_integer": 0, "sign_only_error": 0})
        group["n"] += 1
        for key in ("exact", "strict_integer", "sign_only_error"):
            group[key] += int(row[key])
    tokens = sum(row["generated_tokens"] for row in rows)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is KiB on Linux and bytes on macOS.
    peak_mib = peak / (1024 if sys.platform == "linux" else 1024 * 1024)
    return {"model_repo": "Centauri-Bloom/Bloom-Text-0.3", "revision": revision,
            "artifact_sha256": hashes, "locked_eval_sha256_checked_for_exact_prompt_overlap": locked["sha256"],
            "settings": {"prompt_format": CHAT_TEMPLATE, "temperature": 0, "max_new_tokens": max_new,
                         "seed": LOCKED_EVAL_SEED, "eot_token_id": eot, "dtype": "float32",
                         "engine": "bloom.fastgen.generate_batch", "max_rows": 16, "threads": threads},
            "environment": {"device": "cpu", "system": platform.system(), "architecture": platform.machine(),
                            "python": platform.python_version(), "torch": str(torch.__version__)},
            "summary": {"by_mode_and_sign": groups, "n": n, "exact": sum(row["exact"] for row in rows),
                        "ended": sum(row["ended"] for row in rows), "generated_tokens_including_eot": tokens,
                        "generation_seconds": round(seconds, 3), "tokens_per_second": round(tokens / seconds, 3),
                        "peak_process_rss_mib": round(peak_mib, 2),
                        "validation_loss": None},
            "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--weights-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    report = run(args.checkpoint, args.revision, args.weights_sha256, threads=args.threads)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"]))
