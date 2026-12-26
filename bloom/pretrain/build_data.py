"""Build the tokenizer and the pretraining shards.

On Kaggle (CPU session, internet on):   python -m bloom.pretrain.build_data --out /kaggle/working/data
On the box with local samples:          python -m bloom.pretrain.build_data --out X --local name=path ...

Step 1 trains the 16k digit-split tokenizer on a share-weighted text sample.
Step 2 streams each source and writes uint16 shards with budget = share * total tokens.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

from . import arithmetic, tokenizer as T
from .shards import build_source, write_manifest
from .sources import MIXES, SOURCES, BY_NAME, get_sources, iter_hf, iter_local, texts


def source_texts(src, local, seed):
    if src.name == "arithmetic":
        return None, (p["text"] for p in arithmetic.generate(10 ** 12, seed=seed))
    if src.name in local:
        return "local:" + Path(local[src.name]).name, texts(src, iter_local(local[src.name], seed=seed, columns=src.columns))
    revision, rows = iter_hf(src, seed=seed)
    return revision, texts(src, rows)


def tokenizer_sample(local, chars_total, seed, sources=SOURCES):
    for src in sources:
        budget = int(chars_total * src.share)
        _, it = source_texts(src, local, seed + 7)
        used = 0
        for t in it:
            yield t
            used += len(t)
            if used >= budget:
                break


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--mix", choices=sorted(MIXES), default="s4", help="source mixture profile (default: s4)")
    p.add_argument("--local", "--local-override", dest="local", action="append", default=[],
                   help="name=path to a .jsonl/.parquet file or directory")
    p.add_argument("--only", action="append", default=None, help="limit to these sources")
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--tokenizer-chars", type=float, default=400e6)
    p.add_argument("--tokenizer", default=None, help="reuse an existing tokenizer.json")
    p.add_argument("--total-train-tokens", type=float, default=2.0e9)
    p.add_argument("--val-tokens", type=float, default=1.0e6, help="per source")
    p.add_argument("--shard-tokens", type=int, default=50_000_000)
    p.add_argument("--seed", type=int, default=1003)
    p.add_argument("--val-every", type=int, default=200, help="1 in N documents goes to validation")
    p.add_argument("--allow-incomplete", action="store_true")
    p.add_argument("--tokenizer-only", action="store_true")
    p.add_argument("--min-frequency", type=int, default=2, help="BPE pair min count (tests on tiny samples use 1)")
    a = p.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    local = dict(kv.split("=", 1) for kv in a.local)
    sources = get_sources(a.mix)

    import time
    t_start = time.time()
    tok_path = out / "tokenizer.json"
    if a.tokenizer:
        tok_path.write_text(Path(a.tokenizer).read_text())
    else:
        tj = T.train_tokenizer(tokenizer_sample(local, a.tokenizer_chars, a.seed, sources=sources),
                               vocab_size=a.vocab_size, min_frequency=a.min_frequency)
        problems = T.check_tokenizer(tj, a.vocab_size)
        if problems:
            raise SystemExit("tokenizer problems: " + "; ".join(problems))
        T.save(tj, tok_path)
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    tok = T.load(tok_path)
    print("tokenizer", tok_path, tok_sha, f"({time.time() - t_start:.0f}s)", flush=True)
    if a.tokenizer_only:
        return

    entries = {}
    for src in sources:
        if a.only and src.name not in a.only:
            continue
        t_src = time.time()
        revision, it = source_texts(src, local, a.seed)
        if src.finite:
            # Small curated sources are stored grouped (e.g. Stack Exchange by site), so read
            # them fully (~0.3-0.5 GB of text each) and shuffle, instead of a streaming buffer.
            import random
            it = list(it)
            random.Random(a.seed).shuffle(it)
        budget = int(a.total_train_tokens * src.share)
        entries[src.name] = build_source(src.name, it, tok, out, budget, int(a.val_tokens),
                                         shard_tokens=a.shard_tokens, val_every=a.val_every,
                                         meta={"hf_repo": src.repo, "hf_config": src.config,
                                               "revision": revision, "license": src.license,
                                               "planned_share": src.share, "why": src.why})
        if hasattr(it, "close"):
            it.close()          # stop downloads and delete temp files for this source
        e = entries[src.name]
        print(f"{src.name}: train {e['train']['tokens']:,} tok / {e['train']['docs']:,} docs, "
              f"val {e['val']['tokens']:,}, {e['train_bytes_per_token']:.2f} bytes/token, "
              f"complete={e['complete']}, {time.time() - t_src:.0f}s", flush=True)
    plan = {"mix": a.mix, "total_train_tokens": a.total_train_tokens, "shares": {s.name: s.share for s in sources}}
    m = write_manifest(out, entries, tok_sha, plan, allow_incomplete=a.allow_incomplete,
                       finite={s.name for s in sources if s.finite})
    print(json.dumps({k: round(v["share_actual"], 4) for k, v in m["sources"].items()}))
    print(f"BUILD DONE: {m['train_tokens_total']:,} train tokens in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
