"""Bloom 0.4 (200M) reference config in the top-level configs/ folder."""
import json
import sys
from pathlib import Path

import torch

from bloom.model import Bloom, Config

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs/bloom-0.4-200m.json"


def test_200m_config_loads_and_counts_197m_params():
    raw = json.loads(CONFIG.read_text())
    cfg = Config(**{k: raw[k] for k in ("vocab_size", "context", "width", "heads", "layers")})
    assert (cfg.vocab_size, cfg.context, cfg.width, cfg.heads, cfg.layers) == (16384, 1024, 768, 12, 26)
    with torch.device("meta"):
        model = Bloom(cfg)
    assert sum(p.numel() for p in model.parameters()) == 197_655_552


def test_200m_config_matches_text04_export_identity():
    sys.path.insert(0, str(ROOT / "bloom-100m"))
    from bloom100m import export
    from bloom100m.model import browser_problems, load_config, param_count

    raw = json.loads(CONFIG.read_text())
    assert all(raw[k] == v for k, v in export.TEXT04_ARCH.items())
    cfg = load_config(CONFIG)
    assert param_count(cfg) == 197_655_552 == export.TEXT04_PARAMS
    assert browser_problems(cfg) == []
    # The 0.3 configs must stay distinct so a 0.4 file is never mistaken for the 100M architecture.
    assert load_config(ROOT / "configs/bloom-0.3-98m.json").layers == 12
