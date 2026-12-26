"""Full resume: 12 steps in one go == 6 steps, stop, then resume for 6 more (bit-identical)."""
import json
import shutil
import subprocess
import sys
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from tests.pretrain.conftest import tiny_config, ROOT
from bloom.pretrain import train


def _args(cfg, data, out, *extra):
    return ["--config", str(cfg), "--tokenizer", str(data / "tokenizer.json"), "--data", str(data),
            "--out", str(out), "--total-tokens", str(12 * 4 * 32), "--micro-batch", "2", "--grad-accum", "2",
            "--warmup-steps", "3", "--device", "cpu", "--ckpt-every-steps", "4", "--eval-every-steps", "6",
            "--eval-windows", "2", "--log-every", "1", "--deterministic", *extra]


def _final(out):
    ck = out / "checkpoints"
    d = ck / json.loads((ck / "latest.json").read_text())["checkpoint"]
    return load_file(str(d / "model.safetensors")), json.loads((d / "state.json").read_text())


def test_resume_is_bit_identical(sample_data, tmp_path):
    cfg = tiny_config(tmp_path / "cfg.json")
    train.main(_args(cfg, sample_data, tmp_path / "a"))
    train.main(_args(cfg, sample_data, tmp_path / "b", "--max-steps-this-session", "6"))
    wb6, sb6 = _final(tmp_path / "b")
    assert sb6["step"] == 6
    train.main(_args(cfg, sample_data, tmp_path / "b"))     # same --out: picks up latest
    wa, sa = _final(tmp_path / "a"); wb, sb = _final(tmp_path / "b")
    assert sa["step"] == sb["step"] == 12
    assert sa["data"] == sb["data"] and sa["tokens_seen"] == sb["tokens_seen"]
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k
    assert torch.equal(wb["tokens.weight"], wb["head.weight"])      # tie survives save/resume


def test_resume_from_other_folder_and_leftover_tmp(sample_data, tmp_path):
    """Next Kaggle session: previous output attached read-only elsewhere; a crash left a .tmp dir."""
    cfg = tiny_config(tmp_path / "cfg.json")
    train.main(_args(cfg, sample_data, tmp_path / "s1", "--max-steps-this-session", "5"))
    (tmp_path / "s1/checkpoints/step-0000099.tmp").mkdir()          # simulated crash mid-save
    train.main(_args(cfg, sample_data, tmp_path / "s2", "--resume", str(tmp_path / "s1/checkpoints")))
    _, st = _final(tmp_path / "s2")
    assert st["step"] == 12


def test_resume_refuses_changed_settings(sample_data, tmp_path):
    cfg = tiny_config(tmp_path / "cfg.json")
    train.main(_args(cfg, sample_data, tmp_path / "c", "--max-steps-this-session", "2"))
    with pytest.raises(SystemExit):
        train.main(_args(cfg, sample_data, tmp_path / "c", "--peak-lr", "1e-3"))


def test_extend_total_before_decay(sample_data, tmp_path):
    cfg = tiny_config(tmp_path / "cfg.json")
    out = tmp_path / "e"
    base = _args(cfg, sample_data, out, "--max-steps-this-session", "2")
    train.main(base)
    ext = [a if a != str(12 * 4 * 32) else str(20 * 4 * 32) for a in _args(cfg, sample_data, out)]
    train.main(ext)
    _, st = _final(out)
    assert st["settings"]["total_steps"] == 20 and st["step"] == 20


def test_ddp_two_processes_match_single(sample_data, tmp_path):
    """torchrun with 2 CPU ranks (gloo) == 1 process with the same global batch."""
    cfg = tiny_config(tmp_path / "cfg.json")
    single = _args(cfg, sample_data, tmp_path / "one")
    single[single.index("--grad-accum") + 1] = "4"           # 2 x 4 x 1 = 8 seqs
    train.main(single)
    ddp = _args(cfg, sample_data, tmp_path / "two")           # 2 x 2 x 2 ranks = 8 seqs
    ddp.remove("--deterministic")
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2",
                    "--master_port", "29517", "-m", "bloom.pretrain.train", *ddp], check=True, env=env, cwd=ROOT)
    w1, s1 = _final(tmp_path / "one"); w2, s2 = _final(tmp_path / "two")
    assert s1["step"] == s2["step"] == 6 and s1["data"] == s2["data"]
    for k in w1:
        assert torch.allclose(w1[k], w2[k], atol=2e-5, rtol=1e-4), k


def test_rng_saved_and_restored(sample_data, tmp_path):
    """rng.pt holds python/numpy/torch streams; loading puts them back exactly."""
    import random
    import numpy as np
    cfg = tiny_config(tmp_path / "cfg.json")
    train.main(_args(cfg, sample_data, tmp_path / "r", "--max-steps-this-session", "3"))
    ck = tmp_path / "r/checkpoints"
    d = ck / json.loads((ck / "latest.json").read_text())["checkpoint"]
    st = json.loads((d / "state.json").read_text())
    assert (d / "rng.pt").is_file() and st["rng_sha256"] and st["rng_ranks"] == 1
    assert st["lr"] > 0 and st["world"] == 1
    saved = torch.load(d / "rng.pt", weights_only=False)[0]
    random.seed(5); np.random.seed(5); torch.manual_seed(5)          # scramble
    train.set_rng_state(saved)
    a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    train.set_rng_state(saved)
    assert a == (random.random(), float(np.random.rand()), float(torch.rand(1)))


def test_deadline_stops_early(sample_data, tmp_path):
    import time
    cfg = tiny_config(tmp_path / "cfg.json")
    out = tmp_path / "d"
    train.main(_args(cfg, sample_data, out, "--deadline-unix", str(time.time() + 60)))  # margin 120 s > 60 s
    _, st = _final(out)
    assert st["step"] == 0
    sess = json.loads(next(out.glob("session-*.json")).read_text())
    assert sess["stop_reason"] == "deadline"


def test_allow_data_switch_requires_flag_and_resets_cursors(sample_data, tmp_path):
    """Resuming onto a different manifest requires --allow-data-switch, resets cursors, and preserves step/opt."""
    import hashlib
    from bloom.pretrain import build_data
    from tests.pretrain.conftest import LOCAL

    alt = tmp_path / "alt_data"
    alt_args = [
        "--out", str(alt), "--mix", "s5",
        "--tokenizer", str(sample_data / "tokenizer.json"),
        "--total-train-tokens", "2e5", "--val-tokens", "2000",
        "--shard-tokens", "50000", "--val-every", "10", "--allow-incomplete",
        "--only", "fineweb-edu", "--only", "wikipedia", "--only", "youtube-commons",
        "--local", f"fineweb-edu={LOCAL['fineweb-edu']}",
        "--local", f"wikipedia={LOCAL['fineweb-edu']}",
        "--local", f"youtube-commons={LOCAL['tinystories']}",
    ]
    build_data.main(alt_args)
    old_hash = hashlib.sha256((sample_data / "manifest.json").read_bytes()).hexdigest()
    new_hash = hashlib.sha256((alt / "manifest.json").read_bytes()).hexdigest()
    assert old_hash != new_hash

    cfg = tiny_config(tmp_path / "cfg.json")
    s1 = tmp_path / "s1"
    train.main(_args(cfg, sample_data, s1, "--max-steps-this-session", "4"))
    w4, st4 = _final(s1)
    assert st4["step"] == 4 and st4["settings"]["manifest_sha256"] == old_hash

    # Without --allow-data-switch: refused
    with pytest.raises(SystemExit):
        train.main(_args(cfg, alt, tmp_path / "s2_fail", "--resume", str(s1 / "checkpoints")))

    # With --allow-data-switch: succeeds, keeps step/tokens continuity, resets cursors onto alt manifest
    s2 = tmp_path / "s2_ok"
    train.main(_args(cfg, alt, s2, "--resume", str(s1 / "checkpoints"),
                     "--allow-data-switch", "--max-steps-this-session", "4"))
    w8, st8 = _final(s2)
    assert st8["step"] == 8
    assert st8["tokens_seen"] == 8 * 4 * 32
    assert st8["settings"]["manifest_sha256"] == new_hash
    assert set(st8["data"]["cursors"]) == {"fineweb-edu", "wikipedia", "youtube-commons"}
    assert sum(st8["data"]["cursors"].values()) == 4 * 4 * 32
    assert len(st8["data_switches"]) == 1
    assert st8["data_switches"][0]["at_step"] == 4
    assert st8["data_switches"][0]["from_manifest_sha256"] == old_hash
    assert st8["data_switches"][0]["to_manifest_sha256"] == new_hash
    assert not all(torch.equal(w4[k], w8[k]) for k in w4)
