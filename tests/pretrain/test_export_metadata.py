"""Verify inference exports preserve the exact bytes identified by training."""
import hashlib
import json
import struct
from pathlib import Path

import pytest

from bloom.pretrain import export


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(params=["custom", "repo-default"])
def checkpoint(tmp_path, request):
    config = tmp_path / "source-config.json"
    tokenizer = tmp_path / "source-tokenizer.json"
    config.write_bytes(
        b'{ "width": 64 }\r\n'
        if request.param == "custom"
        else (Path(__file__).resolve().parents[2] / "configs" / "bloom-0.3-100m.json").read_bytes()
    )
    tokenizer.write_bytes(b'{"model": {"vocab": {}}}\n')
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()

    header = json.dumps({"weight": {
        "dtype": "F32", "shape": [1], "data_offsets": [0, 4],
    }}).encode()
    header += b" " * (-len(header) % 8)
    (ckpt / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.25)
    )
    state = {
        "step": 1, "tokens_seen": 32, "params": 1, "skipped_steps": 0,
        "settings": {
            "config_sha256": digest(config.read_bytes()),
            "tokenizer_sha256": digest(tokenizer.read_bytes()),
            "manifest_sha256": "fixture", "peak_lr": 0.0006, "warmup_steps": 1,
            "decay_frac": 0.15, "final_frac": 0.1, "total_steps": 1,
        },
    }
    (ckpt / "state.json").write_text(json.dumps(state))
    return ckpt, config, tokenizer


def test_export_preserves_training_input_bytes(checkpoint, tmp_path):
    ckpt, config, tokenizer = checkpoint
    out = tmp_path / "export"
    export.export(ckpt, config, tokenizer, out)
    metrics = json.loads((out / "metrics.json").read_text())
    for name, source in (("config", config), ("tokenizer", tokenizer)):
        exported = (out / f"{name}.json").read_bytes()
        assert exported == source.read_bytes()
        assert metrics[f"{name}_sha256"] == digest(exported)
    assert metrics["weights_sha256"] == digest((out / "model.safetensors").read_bytes())


@pytest.mark.parametrize("index,name", [(1, "config"), (2, "tokenizer")])
def test_export_rejects_mismatched_inputs_before_writing(checkpoint, tmp_path, index, name):
    source = checkpoint[index]
    source.write_bytes(source.read_bytes() + b" ")
    out = tmp_path / "export"
    with pytest.raises(RuntimeError, match=rf"{name}\.json does not match"):
        export.export(*checkpoint, out)
    assert not out.exists()


def _text04_fixture(checkpoint):
    ckpt, cfg, tok = checkpoint
    cfg.write_text(json.dumps(export.TEXT04_ARCH))
    state_path = ckpt / "state.json"
    state = json.loads(state_path.read_text())
    state["settings"]["config_sha256"] = digest(cfg.read_bytes())
    state["params"] = export.TEXT04_PARAMS
    state["weights_sha256"] = digest((ckpt / "model.safetensors").read_bytes())
    state_path.write_text(json.dumps(state))
    return ckpt, cfg, tok


def test_text04_explicit_identity_and_metadata(checkpoint, tmp_path):
    # The tensor is synthetic: checks export metadata/FP16 conversion, not a real 200M network.
    ckpt, cfg, tok = _text04_fixture(checkpoint)
    out = tmp_path / "text04"
    metrics = export.export(ckpt, cfg, tok, out, model_id=export.TEXT04)
    assert metrics["model"] == "Bloom-Text-0.4 (Bloom 200M)"
    assert metrics["model_id"] == export.TEXT04
    assert metrics["parameters"] == 197655552
    assert metrics["weights_f16_sha256"] == digest((out / "model.f16.safetensors").read_bytes())
    assert metrics["source_shares_basis"] == "recipe_targets_not_measured_exposures"
    assert all("planned_share" in s and "measured_share" not in s for s in metrics["sources"])
    with pytest.raises(RuntimeError, match="cannot be labeled"):
        export.export(ckpt, cfg, tok, tmp_path / "incorrect-default")
    assert not (tmp_path / "incorrect-default").exists()


def test_legacy_identity_still_default(checkpoint, tmp_path):
    metrics = export.export(*checkpoint, tmp_path / "legacy")
    assert metrics["model"] == "Bloom-Text-0.3 (Bloom 100M)"
    assert metrics["model_id"] == export.TEXT03


def test_wrong_architecture_or_unknown_identity_rejected(checkpoint, tmp_path):
    out = tmp_path / "invalid"
    with pytest.raises(RuntimeError, match="requires the verified"):
        export.export(*checkpoint, out, model_id=export.TEXT04)
    with pytest.raises(ValueError, match="Unsupported model identity"):
        export.export(*checkpoint, out, model_id="Bloom-Chat-0.4")
    assert not out.exists()


def test_text04_mismatched_weights_rejected(checkpoint, tmp_path):
    ckpt, cfg, tok = _text04_fixture(checkpoint)
    (ckpt / "model.safetensors").write_bytes(b"changed")
    out = tmp_path / "invalid"
    with pytest.raises(RuntimeError, match="training hash"):
        export.export(ckpt, cfg, tok, out, model_id=export.TEXT04)
    assert not out.exists()


def test_text04_profile_compatible_with_browser_shapes():
    from bloom.pretrain.model import Config, browser_problems, param_count
    cfg = Config(**export.TEXT04_ARCH)
    assert param_count(cfg) == export.TEXT04_PARAMS
    assert not browser_problems(cfg)


def test_explicit_text04_cli(checkpoint, tmp_path):
    import subprocess
    import sys
    ckpt, cfg, tok = _text04_fixture(checkpoint)
    out = tmp_path / "cli"
    cmd = [sys.executable, "-m", "bloom.pretrain.export", "--checkpoint", str(ckpt),
           "--config", str(cfg), "--tokenizer", str(tok), "--out", str(out),
           "--model-id", export.TEXT04]
    result = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[2],
                            check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["model_id"] == export.TEXT04
    assert json.loads((out / "metrics.json").read_text())["model"] == "Bloom-Text-0.4 (Bloom 200M)"
