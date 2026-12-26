"""A checkpoint saved by our trainer must load and run in the browser engines unchanged:
same logits from PyTorch, the pure-JS engine and the WASM engine (Node)."""
import json
import subprocess

import numpy as np
import torch
from tests.pretrain.conftest import ROOT, WEB
from bloom.pretrain.model import Bloom, Config, init_weights, browser_heads_for_width
from bloom.pretrain.export import to_f16


def _save(model, path):
    from safetensors.torch import save_file
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}, str(path))


def _run_node(wpath, ids, tmp_path):
    (tmp_path / "ids.json").write_text(json.dumps(ids))
    subprocess.run(["node", str(ROOT / "tests/pretrain/js/engine_parity.mjs"), str(WEB), str(wpath),
                    str(tmp_path / "ids.json"), str(tmp_path / "out.json")], check=True)
    return json.loads((tmp_path / "out.json").read_text())


def _torch_logits(model, ids):
    prompt, nxt = ids["prompt"], ids["next"]
    seq, outs = list(prompt), []
    with torch.no_grad():
        outs.append(model(torch.tensor([seq]))[0, -1].numpy())
        for t in nxt:
            seq.append(t)
            outs.append(model(torch.tensor([seq]))[0, -1].numpy())
    return np.stack(outs)


def test_js_and_wasm_match_torch(tmp_path):
    width = 128
    cfg = Config(vocab_size=16384, context=64, width=width, heads=browser_heads_for_width(width), layers=2)
    torch.manual_seed(0)
    model = init_weights(Bloom(cfg), seed=3).eval()
    # make it less trivial than init: perturb every parameter a little
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    wpath = tmp_path / "model.safetensors"
    _save(model, wpath)
    rng = np.random.default_rng(1)
    ids = {"prompt": rng.integers(0, 16384, 20).tolist(), "next": rng.integers(0, 16384, 5).tolist()}
    ref = _torch_logits(model, ids)
    r = _run_node(wpath, ids, tmp_path)
    assert r["cfg"] == {"vocab_size": 16384, "context": 64, "width": 128, "heads": 2, "layers": 2}
    assert r["actual"] == r["expected"] == sum(p.numel() for p in model.parameters())
    js = np.array(r["js"])
    assert np.abs(js - ref).max() < 1e-3 * max(1.0, np.abs(ref).max())
    assert r["wasmError"] is None, r["wasmError"]
    wasm = np.array(r["wasm"])
    assert np.abs(wasm - ref).max() < 1e-3 * max(1.0, np.abs(ref).max())
    # the f16 copy the browser prefers also loads and agrees closely
    f16 = tmp_path / "model.f16.safetensors"
    to_f16(wpath, f16)
    r16 = _run_node(f16, ids, tmp_path)
    assert np.abs(np.array(r16["js"]) - ref).max() < 0.05 * max(1.0, np.abs(ref).max())
    assert int(np.argmax(r16["js"][0])) == int(np.argmax(ref[0]))
