import json
import torch
from tests.pretrain.conftest import ROOT
from bloom.pretrain.model import Bloom, Config, load_config, param_count, browser_problems


def test_100m_config_counts_and_browser_limits():
    cfg = load_config(ROOT / "configs/bloom-0.3-100m.json")
    assert (cfg.vocab_size, cfg.context, cfg.width, cfg.heads, cfg.layers) == (16384, 1024, 768, 12, 12)
    assert param_count(cfg) == 98_425_344
    with torch.device("meta"):
        m = Bloom(cfg)
    assert sum(p.numel() for p in m.parameters()) == 98_425_344
    assert browser_problems(cfg) == []


def test_formula_matches_bloom_02():
    cfg = Config(vocab_size=8192, context=512, width=640, heads=10, layers=10)
    assert param_count(cfg) == 54_807_040          # PARAM_COUNT_50M in centauri-bloom
    assert browser_problems(cfg) == []


def test_bad_shapes_are_flagged():
    assert browser_problems(Config(16384, 1024, 768, 8, 12))      # browser would infer 12 heads
    assert browser_problems(Config(16383, 1024, 768, 12, 12))     # vocab % 4
    assert browser_problems(Config(16384, 8192, 768, 12, 12))     # WebGPU workgroup memory
