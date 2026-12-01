import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SAMPLES = ROOT / "samples"
# Browser engine: the repo's live web/bloom when this folder sits inside centauri-bloom,
# else the box snapshot (web-snapshot/, copied from centauri-bloom e93c2ae).
WEB = next((p for p in (ROOT.parent / "web" / "bloom", ROOT / "web-snapshot") if (p / "inference.js").is_file()),
           ROOT / "web-snapshot")

LOCAL = {
    "fineweb-edu": SAMPLES / "fineweb-edu.jsonl",
    "cosmopedia-v2": SAMPLES / "cosmopedia-v2.jsonl",
    "finemath": SAMPLES / "finemath.jsonl",
    "goodwiki": SAMPLES / "goodwiki.jsonl",
    "stackexchange": SAMPLES / "stackexchange.jsonl",
    "tinystories": SAMPLES / "tinystories.jsonl",
}


@pytest.fixture(scope="session")
def sample_data(tmp_path_factory):
    """Real 16k tokenizer + shards built from the small local samples (~5 s)."""
    from bloom100m import build_data
    out = tmp_path_factory.mktemp("data")
    args = ["--out", str(out), "--tokenizer-chars", "30e6", "--total-train-tokens", "1.5e6",
            "--val-tokens", "8000", "--shard-tokens", "100000", "--val-every", "10", "--allow-incomplete",
            "--min-frequency", "1"]
    for k, v in LOCAL.items():
        args += ["--local", f"{k}={v}"]
    build_data.main(args)
    return out


def tiny_config(path, vocab=16384, context=32, width=64, layers=2):
    from bloom100m.model import browser_heads_for_width
    cfg = {"vocab_size": vocab, "context": context, "width": width,
           "heads": browser_heads_for_width(width), "layers": layers}
    Path(path).write_text(json.dumps(cfg))
    return path
