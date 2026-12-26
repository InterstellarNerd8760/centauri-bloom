import json
from types import SimpleNamespace

import pytest

from bloom.checkpoint import config_hash, save_weights, sha256
from bloom.gguf_export import export_gguf, GGUF_NAME
from bloom.model import Bloom, Config

TEXT_03_MODEL = "Bloom-Text-0.3 (Bloom 100M)"


def make_checkpoint(tmp_path):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(["hello hello world world", "a tiny test"],
        trainers.BpeTrainer(vocab_size=280, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                            special_tokens=["<|endoftext|>"]))
    tok = tmp_path / "tokenizer.json"
    tokenizer.save(str(tok))
    cfg = Config(vocab_size=tokenizer.get_vocab_size(), context=16, width=16, heads=2, layers=2)
    state = Bloom(cfg).state_dict()
    weights = tmp_path / "model.safetensors"
    digest = save_weights(weights, state, state)
    return cfg, tok, state, weights, digest


def write_100m_config(path, cfg):
    """Config file as bloom-100m's exporter writes it: extra non-architecture keys, indent=2, no trailing newline."""
    path.write_text(json.dumps({**cfg.__dict__, "notes": "free text", "extra_key": [1, 2]}, indent=2))
    return path


def export_or_fail(*args, may_reject=False):
    """Export, turning a crash (and, unless may_reject, a rejection) into an assertion failure."""
    try:
        return export_gguf(*args)
    except TypeError as exc:
        pytest.fail("export_gguf crashed on the checkpoint: %s" % exc)
    except ValueError as exc:
        if not may_reject:
            pytest.fail("export_gguf rejected the checkpoint: %s" % exc)
        raise


def gguf_string(reader, key):
    return bytes(reader.fields[key].parts[-1]).decode()


def test_gguf_roundtrip(tmp_path):
    import gguf
    cfg, tok, state, weights, digest = make_checkpoint(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg.__dict__))
    metrics = {"config_sha256": config_hash(cfg), "weights_sha256": digest}
    output = export_gguf(weights, config, tok, tmp_path / GGUF_NAME, metrics)
    assert output.read_bytes()[:4] == b"GGUF"
    reader = gguf.GGUFReader(output)
    assert len(reader.tensors) == len(state)
    assert bytes(reader.fields["general.architecture"].parts[-1]) == b"gpt2"
    assert weights.is_file()
    with pytest.raises(ValueError, match="checkpoint hash mismatch"):
        export_gguf(weights, config, tok, tmp_path / "bad.gguf",
                    {**metrics, "weights_sha256": "0"*64})
    assert not (tmp_path / "bad.gguf").exists()


def test_gguf_accepts_100m_track_checkpoint(tmp_path):
    import gguf
    import numpy as np
    from bloom.gguf_export import tensor_mapping
    cfg, tok, state, weights, digest = make_checkpoint(tmp_path)
    config = write_100m_config(tmp_path / "config.json", cfg)
    metrics = {"config_sha256": sha256(config.read_bytes()), "weights_sha256": digest}
    output = export_or_fail(weights, config, tok, tmp_path / GGUF_NAME, metrics)
    reader = gguf.GGUFReader(output)
    tensors = {t.name: t for t in reader.tensors}
    assert len(tensors) == len(state)
    for old, new in tensor_mapping(cfg).items():
        assert np.array_equal(tensors[new].data, state[old].float().numpy())
    assert gguf_string(reader, "centauri.source_config_sha256") == metrics["config_sha256"]
    assert int(reader.fields["gpt2.attention.head_count"].parts[-1][0]) == cfg.heads


def test_gguf_config_hash_conventions(tmp_path):
    cfg, tok, state, weights, digest = make_checkpoint(tmp_path)
    config = write_100m_config(tmp_path / "config.json", cfg)
    for name, value in (("bloom", config_hash(cfg)), ("file", sha256(config.read_bytes()))):
        export_or_fail(weights, config, tok, tmp_path / (name + ".gguf"),
                       {"config_sha256": value, "weights_sha256": digest})
        assert (tmp_path / (name + ".gguf")).is_file()
    for wrong in ("0" * 64, sha256(b"other")):
        with pytest.raises(ValueError, match="Config hash mismatch"):
            export_or_fail(weights, config, tok, tmp_path / "bad.gguf",
                           {"config_sha256": wrong, "weights_sha256": digest}, may_reject=True)
    assert not (tmp_path / "bad.gguf").exists()


def test_gguf_name_comes_from_checkpoint_metrics(tmp_path):
    import gguf
    cfg, tok, state, weights, digest = make_checkpoint(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg.__dict__))
    metrics = {"config_sha256": config_hash(cfg), "weights_sha256": digest}
    named = export_gguf(weights, config, tok, tmp_path / "named.gguf", {**metrics, "model": TEXT_03_MODEL})
    assert gguf_string(gguf.GGUFReader(named), "general.name") == TEXT_03_MODEL
    unnamed = export_gguf(weights, config, tok, tmp_path / "unnamed.gguf", metrics)
    assert gguf_string(gguf.GGUFReader(unnamed), "general.name") == "Centauri Bloom Text 0.1"


class FakeApi:
    token = "tok"

    def __init__(self, shas, moved_to=None):
        self.shas = shas
        self.moved_to = moved_to  # sha every model_info call after the first returns
        self.model_info_revisions = []
        self.commit = None

    def whoami(self):
        return {}

    def model_info(self, repo, revision=None):
        self.model_info_revisions.append(revision)
        if self.moved_to and len(self.model_info_revisions) > 1:
            return SimpleNamespace(sha=self.moved_to)
        return SimpleNamespace(sha=self.shas[revision or "main"])

    def create_commit(self, **kwargs):
        self.commit = kwargs
        return SimpleNamespace(pr_url="https://example.invalid/pr" if kwargs["create_pr"] else None,
                               commit_url="https://example.invalid/commit")


def fake_hub(monkeypatch, source, seen):
    def fake_snapshot(repo, revision=None, token=None, allow_patterns=None):
        seen["snapshot"] = (repo, revision)
        return str(source)
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)


@pytest.mark.parametrize("revision, sha, create_pr", [("main", "a" * 40, True),
                                                      ("refs/pr/8", "b" * 40, False),
                                                      ("dev", "c" * 40, False)])
def test_submit_current_uses_requested_revision(monkeypatch, capsys, tmp_path, revision, sha, create_pr):
    from bloom import gguf_export
    source = tmp_path / "source"
    source.mkdir()
    (source / "metrics.json").write_text("{}")
    seen = {}

    def fake_export(weights, config, tokenizer, output, metrics):
        output.write_bytes(b"GGUF")
        return output

    fake_hub(monkeypatch, source, seen)
    monkeypatch.setattr(gguf_export, "export_gguf", fake_export)
    api = FakeApi({"main": "a" * 40, "refs/pr/8": "b" * 40, "dev": "c" * 40})
    kwargs = {} if revision == "main" else {"revision": revision}
    try:
        gguf_export.submit_current(api, "owner/model", tmp_path / "out", **kwargs)
    except TypeError as exc:
        pytest.fail("submit_current has no revision option: %s" % exc)
    assert seen["snapshot"] == ("owner/model", sha)
    assert {r or "main" for r in api.model_info_revisions} == {revision}
    assert api.commit["parent_commit"] == sha
    assert api.commit["revision"] == revision
    assert api.commit["create_pr"] is create_pr
    assert sha[:12] in api.commit["commit_message"]
    assert "None" not in capsys.readouterr().out


def test_submit_current_refuses_when_revision_moves(monkeypatch, tmp_path):
    from bloom import gguf_export
    source = tmp_path / "source"
    source.mkdir()
    (source / "metrics.json").write_text("{}")
    fake_hub(monkeypatch, source, {})
    monkeypatch.setattr(gguf_export, "export_gguf", lambda *a: tmp_path / "x.gguf")
    api = FakeApi({"refs/pr/8": "b" * 40}, moved_to="c" * 40)
    with pytest.raises(RuntimeError, match="changed"):
        gguf_export.submit_current(api, "owner/model", tmp_path / "out", revision="refs/pr/8")
    assert api.commit is None


@pytest.mark.parametrize("extra, revision, sha, create_pr", [([], "main", "a" * 40, True),
                                                             (["--revision", "refs/pr/8"], "refs/pr/8", "b" * 40, False)])
def test_cli_passes_revision_through(monkeypatch, tmp_path, extra, revision, sha, create_pr):
    import runpy
    import sys
    cfg, tok, state, weights, digest = make_checkpoint(tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(cfg.__dict__))
    (source / "metrics.json").write_text(json.dumps({"config_sha256": config_hash(cfg), "weights_sha256": digest}))
    (source / "model.safetensors").write_bytes(weights.read_bytes())
    (source / "tokenizer.json").write_bytes(tok.read_bytes())
    seen = {}
    fake_hub(monkeypatch, source, seen)
    api = FakeApi({"main": "a" * 40, "refs/pr/8": "b" * 40})
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: api)
    monkeypatch.delitem(sys.modules, "bloom.gguf_export", raising=False)  # run_module warns if already imported
    monkeypatch.setattr("sys.argv", ["gguf_export", "--current", "--output", str(tmp_path / "out"), *extra])
    runpy.run_module("bloom.gguf_export", run_name="__main__")
    assert seen["snapshot"][1] == sha
    assert api.commit["revision"] == revision
    assert api.commit["create_pr"] is create_pr


def test_reject_nonmatching_tokenizer(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from bloom.gguf_export import tokenizer_metadata
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    p = tmp_path / "tokenizer.json"
    tokenizer.save(str(p))
    with pytest.raises(ValueError, match="not supported"):
        tokenizer_metadata(p, 0)


def test_tensor_names_follow_gguf_gpt2_convention():
    """llama.cpp looks up GPT-2 tensors by the names in gguf's tensor table (position_embd, not pos_embd)."""
    import gguf
    from bloom.gguf_export import tensor_mapping
    cfg = Config(vocab_size=280, context=16, width=16, heads=4, layers=2)
    expected = set()
    for tensor in gguf.MODEL_TENSORS[gguf.MODEL_ARCH.GPT2]:
        name = gguf.TENSOR_NAMES[tensor]
        for i in range(cfg.layers):
            expected.add(name.replace("{bid}", str(i)) + ".weight")
            if tensor not in (gguf.MODEL_TENSOR.TOKEN_EMBD, gguf.MODEL_TENSOR.POS_EMBD, gguf.MODEL_TENSOR.OUTPUT):
                expected.add(name.replace("{bid}", str(i)) + ".bias")
    assert set(tensor_mapping(cfg).values()) == expected
    assert "position_embd.weight" in tensor_mapping(cfg).values()
