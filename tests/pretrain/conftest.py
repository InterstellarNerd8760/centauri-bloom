import json
import random
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web" / "bloom"

_SYNTH_DIR = Path(tempfile.mkdtemp(prefix="bloom-pretrain-samples-"))


def _build_synthetic_samples(base: Path) -> dict[str, Path]:
    rng = random.Random(1003)
    # Build >25k distinct pronounceable words + mixed case so 16,384-vocab BPE trains cleanly in ~2s
    onsets = ["b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "z",
              "br", "cl", "cr", "dr", "fl", "fr", "gl", "gr", "pl", "pr", "sc", "sh", "sk", "sl", "sm", "sn", "sp", "st", "sw", "th", "tr", "wh"]
    vowels = ["a", "e", "i", "o", "u", "ai", "ea", "ee", "ie", "oa", "oo", "ou"]
    codas = ["", "b", "c", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "x", "nd", "nt", "rd", "rk", "rn", "rt", "sk", "sp", "st"]
    syllables = [o + v + c for o in onsets for v in vowels for c in codas]
    rng.shuffle(syllables)
    vocab_words = []
    for i in range(28000):
        s1 = syllables[i % len(syllables)]
        s2 = syllables[(i * 7 + 13) % len(syllables)]
        w = s1 + s2 if i % 3 else s1.capitalize() + s2
        vocab_words.append(w)

    def make_paragraph(start_idx: int, n_words: int = 85) -> str:
        chunk = [vocab_words[(start_idx + i) % len(vocab_words)] for i in range(n_words)]
        return " ".join(chunk) + f". Value {start_idx % 97} + {(start_idx * 3) % 89} = {(start_idx % 97) + ((start_idx * 3) % 89)}."

    paths = {}

    for name, count in (("fineweb-edu", 360), ("cosmopedia-v2", 180), ("finemath", 180), ("tinystories", 90)):
        p = base / f"{name}.jsonl"
        with p.open("w") as f:
            for i in range(count):
                text = f"Lesson {name} #{i}: " + make_paragraph(i * 79 + len(name) * 19, 95)
                f.write(json.dumps({"text": text}) + "\n")
        paths[name] = p

    gw = base / "goodwiki.jsonl"
    with gw.open("w") as f:
        for i in range(40):
            body = " ".join(make_paragraph(i * 83 + j * 31, 70) for j in range(5))
            row = {"title": f"Physics Article {i}", "categories": ["Physics", "Thermodynamics"], "markdown": body}
            f.write(json.dumps(row) + "\n")
        for i in range(20):
            row = {"title": f"Dropped Article {i}", "categories": ["English footballers"], "markdown": "Short dropped article."}
            f.write(json.dumps(row) + "\n")
    paths["goodwiki"] = gw

    se = base / "stackexchange.jsonl"
    with se.open("w") as f:
        for i in range(520):
            q = f"How does {vocab_words[i % len(vocab_words)]} relate to {vocab_words[(i * 7) % len(vocab_words)]}?"
            a = make_paragraph(i * 47, 35)
            row = {
                "SOURCE": "stackexchange-physics",
                "INSTRUCTION": q,
                "RESPONSE": a,
                "METADATA": {"answer_score": 5, "question_score": 3},
            }
            f.write(json.dumps(row) + "\n")
        for i in range(30):
            row = {
                "SOURCE": "stackexchange-gaming",
                "INSTRUCTION": "Dropped question?",
                "RESPONSE": "Dropped answer that is definitely longer than forty characters.",
                "METADATA": {"answer_score": 10, "question_score": 5},
            }
            f.write(json.dumps(row) + "\n")
    paths["stackexchange"] = se
    return paths


LOCAL = _build_synthetic_samples(_SYNTH_DIR)


@pytest.fixture(scope="session")
def sample_data(tmp_path_factory):
    """Real 16k tokenizer + shards built from synthetic local fixtures (~3 s)."""
    from bloom.pretrain import build_data
    out = tmp_path_factory.mktemp("data")
    args = ["--out", str(out), "--tokenizer-chars", "30e6", "--total-train-tokens", "1.5e6",
            "--val-tokens", "8000", "--shard-tokens", "100000", "--val-every", "10", "--allow-incomplete",
            "--min-frequency", "1"]
    for k, v in LOCAL.items():
        args += ["--local", f"{k}={v}"]
    build_data.main(args)
    return out


def tiny_config(path, vocab=16384, context=32, width=64, layers=2):
    from bloom.pretrain.model import browser_heads_for_width
    cfg = {"vocab_size": vocab, "context": context, "width": width,
           "heads": browser_heads_for_width(width), "layers": layers}
    Path(path).write_text(json.dumps(cfg))
    return path
