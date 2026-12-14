"""16k byte-level BPE with digits kept as single tokens.

Why this shape: the browser engine (centauri-bloom web/bloom/inference.js, createBPE)
always splits text with the fixed GPT-2 regex and ignores tokenizer.json's pre_tokenizer.
So instead of a Digits pre-tokenizer (which the browser would not reproduce), we train a
normal GPT-2-style byte-level BPE and then delete every merge whose result contains an
ASCII digit. A digit can then never join anything, in Python or in the browser, so
"347" is always 3,4,7 and both sides tokenize identically by construction.
"""
import json
from pathlib import Path

EOT = "<|endoftext|>"
UNK = "<|unk|>"
DIGITS = set("0123456789")


def _byte_alphabet():
    from tokenizers import pre_tokenizers
    return sorted(pre_tokenizers.ByteLevel.alphabet())


def train_tokenizer(texts, vocab_size=16384, margin=1536, min_frequency=2):
    """Train on an iterable of strings and return tokenizer.json as a dict."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE(unk_token=UNK))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size + margin, min_frequency=min_frequency,
                                  special_tokens=[EOT, UNK], initial_alphabet=_byte_alphabet(),
                                  show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    return strip_digit_merges(json.loads(tok.to_str()), vocab_size)


def _pair(m):
    return tuple(m) if isinstance(m, list) else tuple(m.split(" ", 1))


def strip_digit_merges(tj, vocab_size):
    """Drop merges producing digit-containing tokens, trim to exactly vocab_size, re-number."""
    merges = [_pair(m) for m in tj["model"]["merges"]]
    alphabet = _byte_alphabet()
    assert len(alphabet) == 256
    vocab = {EOT: 0, UNK: 1}
    for ch in alphabet:
        vocab.setdefault(ch, len(vocab))
    kept = []
    for a, b in merges:
        if len(vocab) >= vocab_size:
            break
        new = a + b
        if DIGITS & set(new) or new in vocab:
            continue
        if a not in vocab or b not in vocab:   # component was itself dropped
            continue
        vocab[new] = len(vocab)
        kept.append([a, b])
    if len(vocab) != vocab_size:
        raise ValueError(f"only {len(vocab)} tokens after removing digit merges; "
                         f"train on more text or raise margin")
    out = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [
            {"id": 0, "content": EOT, "single_word": False, "lstrip": False, "rstrip": False,
             "normalized": False, "special": True},
            {"id": 1, "content": UNK, "single_word": False, "lstrip": False, "rstrip": False,
             "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
                          "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True,
                    "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": UNK,
                  "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": kept},
    }
    return out


def save(tj, path):
    Path(path).write_text(json.dumps(tj, ensure_ascii=False))


def load(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))


def check_tokenizer(tj, vocab_size=16384):
    """Invariants the trainer and the browser rely on. Returns a list of problems."""
    v = tj["model"]["vocab"]
    problems = []
    if len(v) != vocab_size:
        problems.append(f"vocab {len(v)} != {vocab_size}")
    if sorted(v.values()) != list(range(len(v))):
        problems.append("ids are not contiguous")
    if v.get(EOT) != 0 or v.get(UNK) != 1:
        problems.append("special token ids moved")
    bad = [t for t in v if len(t) > 1 and DIGITS & set(t)]
    if bad:
        problems.append(f"{len(bad)} multi-char tokens contain digits, e.g. {bad[:5]}")
    for a, b in tj["model"]["merges"]:
        if a not in v or b not in v or a + b not in v:
            problems.append(f"merge {a!r}+{b!r} not closed in vocab")
            break
    if vocab_size % 4:
        problems.append("vocab not divisible by 4 (WASM kernels need it)")
    return problems
