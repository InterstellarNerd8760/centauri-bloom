"""Tokenize sources once into uint16 shards plus a manifest the trainer verifies.

Layout:  out/<source>/train-00000.bin ... , out/<source>/val.bin , out/manifest.json
Each document is followed by <|endoftext|> (id 0). Exact-duplicate documents are dropped.
A document goes to validation when sha256(text) % 200 == 0 (0.5%), until val is full.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SHARD_TOKENS = 50_000_000          # ~100 MB per shard file
VAL_EVERY = 200


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _Writer:
    def __init__(self, folder, prefix, shard_tokens):
        self.folder, self.prefix, self.shard_tokens = Path(folder), prefix, shard_tokens
        self.files, self.f, self.n_in_file, self.total = [], None, 0, 0

    def _open(self):
        name = f"{self.prefix}-{len(self.files):05d}.bin" if self.prefix == "train" else f"{self.prefix}.bin"
        self.f = open(self.folder / name, "wb")
        self.files.append(name)
        self.n_in_file = 0

    def write(self, ids):
        arr = np.asarray(ids, dtype=np.uint16)
        while len(arr):
            if self.f is None or (self.prefix == "train" and self.n_in_file >= self.shard_tokens):
                if self.f:
                    self.f.close()
                self._open()
            room = len(arr) if self.prefix != "train" else self.shard_tokens - self.n_in_file
            part, arr = arr[:room], arr[room:]
            self.f.write(part.tobytes())
            self.n_in_file += len(part)
            self.total += len(part)

    def close(self):
        if self.f:
            self.f.close()
            self.f = None


def build_source(name, texts, tokenizer, out_dir, train_tokens, val_tokens,
                 shard_tokens=SHARD_TOKENS, batch_docs=512, eot_id=0, log_every=5_000_000,
                 meta=None, val_every=VAL_EVERY):
    """Consume an iterable of strings until train_tokens and val_tokens are filled."""
    if tokenizer.get_vocab_size() > 65535:
        raise ValueError("uint16 shards need vocab <= 65535")
    folder = Path(out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    train, val = _Writer(folder, "train", shard_tokens), _Writer(folder, "val", shard_tokens)
    seen = set()
    stats = {"train": {"docs": 0, "tokens": 0, "bytes": 0}, "val": {"docs": 0, "tokens": 0, "bytes": 0},
             "duplicates": 0}
    next_log = log_every

    def flush(batch):
        nonlocal next_log
        encs = tokenizer.encode_batch([t for t, _ in batch], add_special_tokens=False)
        for (text, split), enc in zip(batch, encs):
            w, target = (val, val_tokens) if split == "val" else (train, train_tokens)
            if stats[split]["tokens"] >= target:
                continue
            ids = enc.ids + [eot_id]
            w.write(ids)
            s = stats[split]
            s["docs"] += 1; s["tokens"] += len(ids); s["bytes"] += len(text.encode("utf-8"))
        if stats["train"]["tokens"] >= next_log:
            print(f"{name}: {stats['train']['tokens']:,} train tokens", flush=True)
            next_log += log_every

    batch = []
    for text in texts:
        if stats["train"]["tokens"] >= train_tokens and stats["val"]["tokens"] >= val_tokens:
            break
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        if digest in seen:
            stats["duplicates"] += 1
            continue
        seen.add(digest)
        split = "val" if int.from_bytes(digest[:8], "big") % val_every == 0 else "train"
        batch.append((text, split))
        if len(batch) >= batch_docs:
            flush(batch); batch = []
    if batch:
        flush(batch)
    train.close(); val.close()
    files = {fn: {"sha256": _sha_file(folder / fn), "tokens": os.path.getsize(folder / fn) // 2}
             for fn in train.files + val.files}
    entry = {"train_files": train.files, "val_file": val.files[0] if val.files else None,
             "files": files, **stats,
             "complete": stats["train"]["tokens"] >= train_tokens and stats["val"]["tokens"] >= val_tokens,
             "requested_train_tokens": train_tokens, "requested_val_tokens": val_tokens}
    for split in ("train", "val"):
        s = stats[split]
        entry[f"{split}_bytes_per_token"] = s["bytes"] / max(1, s["tokens"])
    if meta:
        entry.update(meta)
    return entry


def write_manifest(out_dir, entries, tokenizer_sha256, plan, allow_incomplete=False, finite=()):
    """Every source must fill its budget, except `finite` curated sources, which only need
    at least half of it (they are used about once and simply weigh a little less)."""
    bad = [k for k, e in entries.items()
           if not (e["complete"] or (k in finite and e["train"]["tokens"] >= e["requested_train_tokens"] // 2
                                     and e["val"]["tokens"] > 0))]
    if bad and not allow_incomplete:
        raise RuntimeError(f"sources ran out before their budget: {bad}")
    total = sum(e["train"]["tokens"] for e in entries.values())
    for e in entries.values():
        e["share_actual"] = e["train"]["tokens"] / max(1, total)
    manifest = {"version": 1, "tokenizer_sha256": tokenizer_sha256, "train_tokens_total": total,
                "plan": plan, "sources": entries}
    path = Path(out_dir) / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def manifest_sha256(out_dir):
    return _sha_file(Path(out_dir) / "manifest.json")


def verify_files(out_dir, manifest=None):
    out_dir = Path(out_dir)
    manifest = manifest or json.loads((out_dir / "manifest.json").read_text())
    for name, e in manifest["sources"].items():
        for fn, info in e["files"].items():
            if _sha_file(out_dir / name / fn) != info["sha256"]:
                raise RuntimeError(f"shard hash mismatch: {name}/{fn}")
    return True
