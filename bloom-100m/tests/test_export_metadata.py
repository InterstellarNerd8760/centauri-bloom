"""Verify inference exports preserve the exact bytes identified by training."""
import hashlib
import json
import struct
from pathlib import Path

import pytest

from bloom100m import export


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(params=["custom", "repo-default"])
def checkpoint(tmp_path, request):
    config = tmp_path / "source-config.json"
    tokenizer = tmp_path / "source-tokenizer.json"
    config.write_bytes(
        b'{ "width": 64 }\r\n'
        if request.param == "custom"
        else (Path(__file__).resolve().parents[1] / "configs" / "bloom-0.3-100m.json").read_bytes()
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
