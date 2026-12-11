"""Qwen3, written out.

One forward pass serves every decoding mode. The caller gives the new tokens, their positions and which of
the new tokens each one may see (`mask`); every token also sees the committed prefix in the cache.
Plain decoding passes one token, a chain passes a lower-triangular mask, a tree passes its ancestor mask.

Weights are read straight from the checkpoint's safetensors files. The only thing this module takes from a
library is `scaled_dot_product_attention`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from .cache import KVCache

KV_BUCKET = 256   # attention reads the cache up to a multiple of this, so a run sees few distinct shapes


@dataclass
class Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool

    @classmethod
    def from_json(cls, path: Path) -> "Config":
        raw = json.loads(Path(path).read_text())
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalise in fp32: in bf16 the mean of squares loses the bits that matter.
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(x.dtype)


class Rotary(nn.Module):
    """Rotary embeddings in the rotate-half layout: dimension i pairs with dimension i + D/2."""

    def __init__(self, head_dim: int, theta: float, max_pos: int = 32768):
        super().__init__()
        # Angles in float64: position x frequency reaches ~3e4 rad, where fp32 keeps only ~3 decimals.
        inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
        angles = torch.outer(torch.arange(max_pos, dtype=torch.float64), inv_freq)       # [P, D/2]
        angles = torch.cat([angles, angles], dim=-1)                                     # [P, D], both halves
        self.register_buffer("cos", angles.cos().float(), persistent=False)
        self.register_buffer("sin", angles.sin().float(), persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """x: [B, H, T, D], positions: [B, T]."""
        cos = self.cos[positions][:, None].to(x.dtype)                                  # [B, 1, T, D]
        sin = self.sin[positions][:, None].to(x.dtype)
        # Rotating the pair (a, b) by angle t gives (a cos t - b sin t, b cos t + a sin t); with a in the first
        # half and b in the second, that is x * cos + (-b, a) * sin.
        half = x.shape[-1] // 2
        rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        self.layer = layer
        self.n_heads, self.n_kv, self.d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.d, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.d, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.d, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.d, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.d, cfg.rms_norm_eps)   # Qwen3 normalises each head's query and key
        self.k_norm = RMSNorm(self.d, cfg.rms_norm_eps)

    def forward(self, x, positions, rotary: Rotary, cache: KVCache, mask: torch.Tensor, kv_len: int,
                offset: int):
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.n_heads, self.d)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv, self.d)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.d).transpose(1, 2)
        q, k = rotary(q, positions), rotary(k, positions)
        cache.write(self.layer, k, v, offset)
        keys, values = cache.view(self.layer, kv_len)
        # mask[:, None] adds the head axis (one mask for all heads); enable_gqa lets each key-value head serve
        # its group of query heads without copying it.
        out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask[:, None], enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, self.n_heads * self.d))


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, positions, rotary, cache, mask, kv_len, offset):
        x = x + self.self_attn(self.input_layernorm(x), positions, rotary, cache, mask, kv_len, offset)
        return x + self.mlp(self.post_attention_layernorm(x))


def attention_mask(lengths: torch.Tensor, pending: torch.Tensor, kv_len: int) -> torch.Tensor:
    """Which cache rows each new token attends to: [B, T, kv_len] bool.

    lengths: [B] committed rows per sequence, visible to every new token.
    pending: [B, T, P] which of the P pending rows each new token sees.
    Rows past the pending region are stale (rejected drafts, earlier rounds) and stay hidden.
    """
    B, T, P = pending.shape
    attend = torch.zeros(B, T, kv_len, dtype=torch.bool, device=pending.device)
    for b, n in enumerate(lengths.tolist()):           # one sync for the whole batch; B is small
        attend[b, :, :n] = True
        attend[b, :, n:n + P] = pending[b]
    return attend


@dataclass
class Output:
    logits: torch.Tensor                 # [B, T, V]
    hidden: torch.Tensor                 # [B, T, H], the last block's output before the final norm
    taps: list[torch.Tensor]             # outputs of the blocks listed in `Qwen3.taps`, each [B, T, H]


class Qwen3(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rotary = Rotary(cfg.head_dim, cfg.rope_theta)
        n = cfg.num_hidden_layers
        self.taps = (1, n // 2, n - 3)   # low, middle and high features for the draft head

    def new_cache(self, batch: int, max_len: int) -> KVCache:
        p = self.lm_head.weight
        return KVCache(self.cfg.num_hidden_layers, batch, self.cfg.num_key_value_heads, self.cfg.head_dim,
                       max_len, p.dtype, p.device)

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor, cache: KVCache, mask: torch.Tensor | None = None,
                depth: torch.Tensor | None = None, offset: int = 0) -> Output:
        """Run T new tokens per sequence past the committed prefix. The cache is written, not committed.

        tokens: [B, T]
        offset: pending rows already written this round; the new rows go after them.
        mask:   [B, T, offset + T] or [T, offset + T] bool, which pending rows (earlier ones and this pass's,
                itself included) each new token sees. The committed prefix is always visible.
                Default: every earlier pending row, and causal within the pass.
        depth:  [B, T] or [T] position of each token counted from the end of the prefix.
                Default offset .. offset + T - 1.
        """
        B, T = tokens.shape
        dev = tokens.device
        pending = offset + T                            # pending rows once this pass is written
        if mask is None:
            # Token i of this pass is pending row offset + i: it sees every row up to and including its own.
            mask = torch.ones(T, pending, dtype=torch.bool, device=dev).tril(diagonal=offset)
        if depth is None:
            depth = torch.arange(offset, pending, device=dev)
        mask = mask.expand(B, T, pending)
        positions = cache.lengths[:, None] + depth.expand(B, T)

        need = int(cache.lengths.max()) + pending
        if need > cache.max_len:
            raise ValueError(f"cache holds {cache.max_len} rows, this pass needs {need}")
        kv_len = min(cache.max_len, math.ceil(need / KV_BUCKET) * KV_BUCKET)
        attend = attention_mask(cache.lengths, mask, kv_len)

        x = self.embed_tokens(tokens)
        taps = []
        for i, block in enumerate(self.layers):
            x = block(x, positions, self.rotary, cache, attend, kv_len, offset)
            if i in self.taps:
                taps.append(x)
        logits = self.lm_head(self.norm(x))
        return Output(logits=logits, hidden=x, taps=taps)

    @classmethod
    def load(cls, path: str | Path, dtype=torch.bfloat16, device="cpu") -> "Qwen3":
        """Load from a local checkpoint directory or a Hugging Face repo id."""
        path = Path(path)
        if not path.exists():
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(str(path), allow_patterns=["*.json", "*.safetensors"], token=False))
        cfg = Config.from_json(path / "config.json")
        with torch.device("meta"):                     # shapes only, no memory: the real weights replace them
            model = cls(cfg)
        state = {}
        for shard in sorted(path.glob("*.safetensors")):
            with safe_open(shard, "pt") as f:
                for name in f.keys():
                    state[name.removeprefix("model.")] = f.get_tensor(name).to(dtype)
        if cfg.tie_word_embeddings:                    # small Qwen3s reuse the embedding as the output layer
            state["lm_head.weight"] = state["embed_tokens.weight"]
        model.load_state_dict(state, strict=False, assign=True)
        model.rotary = Rotary(cfg.head_dim, cfg.rope_theta)                  # buffers aren't in the file
        missing = [n for n, p in model.named_parameters() if p.is_meta]
        if missing:
            raise ValueError(f"checkpoint lacks {missing[:3]}")
        return model.to(device).eval()
