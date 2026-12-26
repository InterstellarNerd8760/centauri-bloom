import json
from bloom.pretrain import tokenizer as T


def test_tokenizer_invariants(sample_data):
    tj = json.loads((sample_data / "tokenizer.json").read_text())
    assert T.check_tokenizer(tj, 16384) == []


def test_digits_are_single_tokens(sample_data):
    tok = T.load(sample_data / "tokenizer.json")
    for text in ["347", " 2026", "x=12345", "3.14159", "$1,000,000", "12 times 5 is 60"]:
        enc = tok.encode(text)
        for piece in enc.tokens:
            digits = [c for c in piece if c.isdigit()]
            assert len(digits) <= 1 and (not digits or len(piece) == 1), (text, enc.tokens)
        assert tok.decode(enc.ids) == text
    assert tok.encode("347").tokens == ["3", "4", "7"]


def test_specials(sample_data):
    tok = T.load(sample_data / "tokenizer.json")
    assert tok.token_to_id("<|endoftext|>") == 0 and tok.token_to_id("<|unk|>") == 1
    assert tok.get_vocab_size() == 16384
