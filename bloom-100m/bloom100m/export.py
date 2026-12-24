"""Turn a training checkpoint into the files the HF repo and the browser playground use.

Writes model.safetensors (F32, tied matrix stored under both names like Bloom 0.2),
model.f16.safetensors (the browser prefers it), config.json, tokenizer.json, metrics.json.
Nothing is uploaded. Select the release identity explicitly for the 200M track;
legacy Text 0.3 callers keep their existing default.
"""
import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

import numpy as np

from .integrity import sha256_file
from .sources import SOURCES

# Release identities are declared by the caller, never inferred from the parameter count.
TEXT03 = "Bloom-Text-0.3"
TEXT04 = "Bloom-Text-0.4"
MODEL_LABELS = {TEXT03: "Bloom-Text-0.3 (Bloom 100M)", TEXT04: "Bloom-Text-0.4 (Bloom 200M)"}
TEXT04_ARCH = {"vocab_size": 16384, "context": 1024, "width": 768, "heads": 12, "layers": 26}
TEXT04_PARAMS = 197_655_552


def _validate_identity(model_id, config_bytes, state):
    if model_id not in MODEL_LABELS:
        raise ValueError(f"Unsupported model identity: {model_id!r}")
    cfg = json.loads(config_bytes)
    is_text04_arch = all(cfg.get(k) == v for k, v in TEXT04_ARCH.items())
    if model_id == TEXT04:
        if not is_text04_arch or state["params"] != TEXT04_PARAMS:
            raise RuntimeError("Bloom-Text-0.4 requires the verified 197,655,552-parameter architecture")
        if not state.get("weights_sha256"):
            raise RuntimeError("Bloom-Text-0.4 checkpoint must record its weights SHA-256")
    elif is_text04_arch or state["params"] == TEXT04_PARAMS:
        raise RuntimeError("200M checkpoint cannot be labeled Bloom-Text-0.3; pass --model-id Bloom-Text-0.4")


def to_f16(src, dst):
    b = open(src, "rb").read()
    n = struct.unpack("<Q", b[:8])[0]
    h = json.loads(b[8:8 + n]); base = 8 + n
    out_h, chunks, off = {}, [], 0
    for k, v in h.items():
        if k == "__metadata__":
            out_h[k] = {**v, "converted_from": "model.safetensors (F32)"}
            continue
        s, e = v["data_offsets"]
        raw = np.frombuffer(b[base + s:base + e], dtype="<f4").astype("<f2").tobytes()
        out_h[k] = {"dtype": "F16", "shape": v["shape"], "data_offsets": [off, off + len(raw)]}
        chunks.append(raw); off += len(raw)
    hb = json.dumps(out_h, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(dst, "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb)
        for c in chunks:
            f.write(c)


def export(ckpt_dir, config_path, tokenizer_path, out_dir, eval_json=None, *, model_id=TEXT03):
    ckpt_dir, out = Path(ckpt_dir), Path(out_dir)
    state = json.loads((ckpt_dir / "state.json").read_text())
    settings = state["settings"]
    config_bytes = Path(config_path).read_bytes()
    tokenizer_bytes = Path(tokenizer_path).read_bytes()
    # Training records byte hashes, so verify and write the same bytes unchanged.
    for name, data in (("config", config_bytes), ("tokenizer", tokenizer_bytes)):
        if hashlib.sha256(data).hexdigest() != settings[f"{name}_sha256"]:
            raise RuntimeError(f"{name}.json does not match the checkpoint's training hash")

    _validate_identity(model_id, config_bytes, state)
    weights = ckpt_dir / "model.safetensors"
    weights_sha256 = sha256_file(weights)
    if state.get("weights_sha256") and state["weights_sha256"] != weights_sha256:
        raise RuntimeError("model.safetensors does not match the checkpoint's training hash")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(weights, out / "model.safetensors")
    to_f16(out / "model.safetensors", out / "model.f16.safetensors")
    (out / "tokenizer.json").write_bytes(tokenizer_bytes)
    (out / "config.json").write_bytes(config_bytes)
    metrics = {
        "model": MODEL_LABELS[model_id], "model_id": model_id, "training_track": "pretraining", "init": "random",
        "step": state["step"], "train_tokens": state["tokens_seen"], "parameters": state["params"],
        "skipped_steps": state["skipped_steps"], "last_val": state.get("last_val"), "best": state.get("best"),
        "weights_sha256": sha256_file(out / "model.safetensors"),
        "weights_f16_sha256": sha256_file(out / "model.f16.safetensors"),
        "config_sha256": state["settings"]["config_sha256"],
        "tokenizer_sha256": state["settings"]["tokenizer_sha256"],
        "data_manifest_sha256": state["settings"]["manifest_sha256"],
        "schedule": {k: state["settings"][k] for k in ("peak_lr", "warmup_steps", "decay_frac", "final_frac", "total_steps")},
        "source_shares_basis": "recipe_targets_not_measured_exposures",
        "sources": [{"name": s.name, "hf": s.repo, "config": s.config, "planned_share": s.share, "license": s.license}
                    for s in SOURCES],
    }
    if eval_json and Path(eval_json).is_file():
        ev = json.loads(Path(eval_json).read_text())
        if ev.get("step") != state["step"]:
            raise RuntimeError("eval report is for a different step than the checkpoint")
        metrics["eval"] = {"val_bits_per_byte": {k: v["bits_per_byte"] for k, v in ev["val"].items()},
                           "locked_arithmetic_plain_exact": ev["arithmetic"]["plain_exact"],
                           "locked_arithmetic_chat_exact": ev["arithmetic"]["chat_exact"],
                           "locked_arithmetic_n": ev["arithmetic"]["n"], "locked_eval_sha256": ev.get("locked_eval_sha256")}
        if Path(eval_json).resolve() != (out / "eval.json").resolve():
            shutil.copyfile(eval_json, out / "eval.json")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--eval-json", default=None)
    p.add_argument("--model-id", choices=tuple(MODEL_LABELS), default=TEXT03,
                   help="Explicit release identity (default: legacy Bloom-Text-0.3)")
    a = p.parse_args()
    m = export(a.checkpoint, a.config, a.tokenizer, a.out, a.eval_json, model_id=a.model_id)
    print(json.dumps({k: v for k, v in m.items() if k != "sources"}, indent=2))
