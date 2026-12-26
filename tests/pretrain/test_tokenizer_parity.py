"""The browser tokenizer (web/bloom/inference.js createBPE, run in Node) must give exactly
the same ids as the Python tokenizer used to build the shards."""
import json
import subprocess
from pathlib import Path

import pytest
from tests.pretrain.conftest import LOCAL, WEB, ROOT
from bloom.pretrain import tokenizer as T, arithmetic

TRICKY = [
    "Hello, world!", "  two leading spaces", "trailing spaces   ", "tabs\tand\nnewlines\n\n\n",
    "  12 apples", "1st 2nd 3rd 4th", "year 1999, then 2026.", "-42 + 3.5e10 = ?", "x²+y³ ½ ¼ Ⅻ ٣",
    "don't won't it's we're I'll they've I'd", "naïve café résumé", "Здравствуйте мир", "日本語のテキスト",
    "emoji 🌸🚀 mixed", "a\u00a0b\u2009c", "    def f(x):\n        return x*2\n", "$$\\frac{a}{b}$$ and $x^2$",
    "User: What is 12 times 5?\nAssistant: 60", "   ", "\n", "end with digit 7", "007 0.5 .5 5.",
    "multi   spaces   between", "A–B — C … “quotes” ‘single’", "\r\nwindows line\r\n",
]


def _cases(tok):
    texts = list(TRICKY)
    for path in LOCAL.values():
        for i, line in enumerate(open(path)):
            if i >= 40:
                break
            row = json.loads(line)
            t = row.get("text") or row.get("markdown") or ((row.get("INSTRUCTION") or "") + "\n" + (row.get("RESPONSE") or ""))
            texts.append(t[:4000])
    texts += [p["text"] for p in arithmetic.generate(200, seed=5)]
    texts = [t for t in texts if t and "<|" not in t]
    return [{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids} for t in texts]


def _run(tok_path, tmp_path):
    tok = T.load(tok_path)
    cases = _cases(tok)
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    subprocess.run(["node", str(ROOT / "tests/pretrain/js/tokenizer_parity.mjs"), str(WEB), str(tok_path),
                    str(tmp_path / "cases.json"), str(tmp_path / "out.json")], check=True)
    return json.loads((tmp_path / "out.json").read_text())


def test_parity_new_tokenizer(sample_data, tmp_path):
    r = _run(sample_data / "tokenizer.json", tmp_path)
    assert r["cases"] > 250
    assert r["mismatches"] == [], r["mismatches"][:3]
    assert r["decodeFailures"] == 0


def test_digit_pretokenizer_would_not_match(tmp_path):
    """Why we strip digit merges instead of using a Digits pre-tokenizer: the browser ignores
    pre_tokenizer, so a Digits-pretokenized BPE disagrees with it on some inputs."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=2000, special_tokens=["<|endoftext|>", "<|unk|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    texts = [json.loads(l).get("text", "") for l in open(LOCAL["fineweb-edu"])] + ["  12  34   56"] * 50
    tok.train_from_iterator(texts, trainer=tr)
    p = tmp_path / "digits.json"; tok.save(str(p))
    r = _run(p, tmp_path)
    assert r["mismatches"], "expected the naive Digits tokenizer to disagree with the browser"


@pytest.mark.skipif(not Path("/workspace/bloom-speed/tokenizer.json").exists(), reason="0.2 tokenizer not on box")
def test_harness_control_bloom02_tokenizer(tmp_path):
    """Control: the live Bloom 0.2 tokenizer also matches the browser id-for-id. (It can't
    round-trip many texts because its alphabet lacks some bytes, so many non-ASCII characters such as ï or 日 become <|unk|>;
    the new tokenizer keeps all 256 bytes, which test_parity_new_tokenizer checks.)"""
    r = _run(Path("/workspace/bloom-speed/tokenizer.json"), tmp_path)
    assert r["cases"] > 250 and r["mismatches"] == []
