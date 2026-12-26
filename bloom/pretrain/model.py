"""Bloom transformer, byte-for-byte the same module layout as centauri-bloom bloom/model.py
(so state-dict names match web/bloom), plus GPT-2-style init for from-scratch training."""
from dataclasses import dataclass
import json
import math
import torch
from torch import nn

ARCH_KEYS = ("vocab_size", "context", "width", "heads", "layers")


@dataclass(frozen=True)
class Config:
    vocab_size: int = 256
    context: int = 32
    width: int = 64
    heads: int = 4
    layers: int = 2


def load_config(path):
    raw = json.loads(open(path).read())
    return Config(**{k: raw[k] for k in ARCH_KEYS})


class Bloom(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.width)
        self.positions = nn.Embedding(config.context, config.width)
        layer = nn.TransformerEncoderLayer(
            config.width, config.heads, 4 * config.width,
            dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(config.width)
        self.head = nn.Linear(config.width, config.vocab_size, bias=False)
        self.head.weight = self.tokens.weight

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        n = tokens.shape[1]
        if not 1 <= n <= self.config.context:
            raise ValueError("sequence exceeds context")
        positions = torch.arange(n, device=tokens.device)
        hidden = self.tokens(tokens) + self.positions(positions)
        mask = torch.ones(n, n, device=tokens.device, dtype=torch.bool).triu(1)
        return self.head(self.norm(self.blocks(hidden, mask=mask, is_causal=True)))


def init_weights(model: Bloom, seed: int):
    """GPT-2 init: N(0, 0.02) everywhere, residual output projections scaled by 1/sqrt(2L),
    zero biases, LayerNorm at 1/0. (nn.TransformerEncoder deep-copies one layer, so without
    this every block would start identical.)"""
    g = torch.Generator().manual_seed(seed)
    std, L = 0.02, model.config.layers
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.zero_()
            elif "norm" in name:
                p.fill_(1.0)
            elif name.endswith("out_proj.weight") or name.endswith("linear2.weight"):
                p.copy_(torch.randn(p.shape, generator=g) * (std / math.sqrt(2 * L)))
            else:
                p.copy_(torch.randn(p.shape, generator=g) * std)
    return model


def param_count(cfg) -> int:
    """Same formula as architectureParams() in web/bloom/inference.js (tied head counted once)."""
    v, t, w, l = cfg.vocab_size, cfg.context, cfg.width, cfg.layers
    return v * w + t * w + l * (12 * w * w + 13 * w) + 2 * w


def browser_heads_for_width(width: int) -> int:
    """Mirror of headsForWidth() in web/bloom/inference.js: the chat worker infers heads
    from width and ignores config.json, so config heads must equal this."""
    if width == 640: return 10
    if width == 384: return 6
    if width == 64: return 4
    if width % 64 == 0: return width // 64
    raise ValueError(f"browser cannot infer heads for width {width}")


def browser_problems(cfg, max_storage_binding=134_217_728, workgroup_bytes=16_384):
    """Shape limits from web/bloom (inference.js, fast-engine.js, gpu-engine.js at
    centauri-bloom e93c2ae). Returns a list of problems; empty means it should run."""
    p = []
    if cfg.width % cfg.heads:
        p.append("width not divisible by heads")
    try:
        if browser_heads_for_width(cfg.width) != cfg.heads:
            p.append("heads != headsForWidth(width); browser would mis-split attention")
    except ValueError as e:
        p.append(str(e))
    hd = cfg.width // cfg.heads
    if cfg.width % 4 or hd % 4 or cfg.vocab_size % 4:
        p.append("WASM kernels need width, head dim and vocab divisible by 4")
    # gpu-engine attention keeps sc[CTX] + red[64] + qs[HD] f32 in workgroup memory
    if 4 * (cfg.context + 64 + hd) > workgroup_bytes:
        p.append("context too large for WebGPU workgroup memory")
    biggest = 4 * max(cfg.vocab_size * cfg.width, 4 * cfg.width * cfg.width,
                      cfg.context * 4 * cfg.width)
    if biggest > max_storage_binding:
        p.append("largest f32 tensor exceeds the 128 MiB WebGPU binding the engine requests")
    return p
