"""Regression checks for preserving pinned checkpoint files during GGUF export."""
import hashlib
import json

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from bloom.checkpoint import config_hash, save_weights
from bloom.gguf_export import export_gguf
from bloom.model import Bloom, Config


def _fixture(tmp_path, tokenizer_name="tokenizer.json"):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(["hello hello world world", "a tiny test"],
        trainers.BpeTrainer(vocab_size=280, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                            special_tokens=["<|endoftext|>"]))
    tok = tmp_path / tokenizer_name
    tokenizer.save(str(tok))
    cfg = Config(vocab_size=tokenizer.get_vocab_size(), context=16, width=16, heads=2, layers=2)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg.__dict__))
    weights = tmp_path / "model.safetensors"
    state = Bloom(cfg).state_dict()
    digest = save_weights(weights, state, state)
    metrics = {"config_sha256": config_hash(cfg), "weights_sha256": digest,
               "tokenizer_sha256": hashlib.sha256(tok.read_bytes()).hexdigest()}
    return weights, config, tok, metrics


def test_export_rejects_wrong_same_size_tokenizer(tmp_path):
    weights, config, tok, metrics = _fixture(tmp_path)
    spec = json.loads(tok.read_text())
    vocab = spec["model"]["vocab"]
    vocab["a"], vocab["b"] = vocab["b"], vocab["a"]
    tok.write_text(json.dumps(spec))
    # This is still a valid BPE and has exactly the original vocabulary size.
    assert Tokenizer.from_file(str(tok)).get_vocab_size() == len(vocab)
    out = tmp_path / "output.gguf"
    with pytest.raises(ValueError, match="[Tt]okenizer hash mismatch"):
        export_gguf(weights, config, tok, out, metrics)
    assert not out.exists()


def test_export_keeps_tokenizer_when_name_matches_old_temp_path(tmp_path):
    weights, config, tok, metrics = _fixture(tmp_path, "output.gguf.tmp")
    source_bytes = tok.read_bytes()
    out = tmp_path / "output.gguf"
    export_gguf(weights, config, tok, out, metrics)
    assert out.read_bytes()[:4] == b"GGUF"
    assert tok.read_bytes() == source_bytes
    import gguf
    reader = gguf.GGUFReader(out)
    actual = bytes(reader.fields["centauri.source_tokenizer_sha256"].parts[-1]).decode()
    assert actual == metrics["tokenizer_sha256"]
