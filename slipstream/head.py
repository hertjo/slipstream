"""The draft head.

Instead of a separate model, the drafter is one transformer block that reads the target's own features.
Its input at row t is a pair (g_t, x_{t+1}): a feature for position t and the token that follows it. Its
output is a feature for position t+1, which the target's frozen `lm_head` turns into a distribution for
x_{t+2}. To draft further, the head feeds its own output back in as the next pair's feature.

g_t is a fused feature: hidden states from three target layers (low, middle, high) mapped to the hidden
size by one linear layer. Low layers keep what the token was; high layers know what comes next.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .cache import KVCache
from .model import Block, Config, Qwen3, RMSNorm, attention_window, rotate


@dataclass
class HeadConfig:
    fused: bool = True          # three target layers, or only the last one (ablation)


class Head(nn.Module):
    def __init__(self, target: Qwen3, config: HeadConfig = HeadConfig()):
        super().__init__()
        cfg: Config = target.cfg
        H = cfg.hidden_size
        self.config = config
        self.fuse = nn.Linear((3 if config.fused else 1) * H, H, bias=False)
        self.fc = nn.Linear(2 * H, H, bias=False)              # [feature ; token embedding] -> H
        self.block = Block(cfg, layer=0)                       # layer 0 of the head's own one-layer cache
        self.norm = RMSNorm(H, cfg.rms_norm_eps)
        # The head borrows the target's embedding and lm_head. Held in a list so nn.Module does not register the
        # target as a submodule: its frozen billions would otherwise land in the head's optimizer and checkpoint.
        self._target = [target]

    @property
    def target(self) -> Qwen3:
        return self._target[0]

    def features(self, taps: list[torch.Tensor], hidden: torch.Tensor) -> torch.Tensor:
        """g from a target pass: the fused taps, or the last hidden state for the ablation."""
        raw = torch.cat(taps, -1) if self.config.fused else hidden
        return self.fuse(raw.to(self.fuse.weight.dtype))     # the target may run in bf16, the head in fp32

    # The borrowed target layers may be in bf16 while the head trains in fp32, so cast at the boundary.
    def logits(self, h: torch.Tensor) -> torch.Tensor:
        lm_head = self.target.lm_head
        return lm_head(self.norm(h).to(lm_head.weight.dtype))

    def pair_inputs(self, g: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        embedding = self.target.embed(tokens).to(g.dtype)
        return self.fc(torch.cat([g, embedding], -1))

    # ------------------------------------------------------------------ drafting
    def new_cache(self, batch: int, max_len: int) -> KVCache:
        cfg = self.target.cfg
        p = self.fc.weight
        return KVCache(1, batch, cfg.num_key_value_heads, cfg.head_dim, max_len, p.dtype, p.device)

    @torch.no_grad()
    def draft_pass(self, g: torch.Tensor, tokens: torch.Tensor, cache: KVCache, mask: torch.Tensor | None,
                   depth: torch.Tensor, offset: int) -> torch.Tensor:
        """Run pairs past the cache like `Qwen3.forward`. Returns the output features [B, T, H]."""
        B, T = tokens.shape
        angles = self.target.rotary.at(cache.starts() + depth.expand(B, T), g.dtype)
        attend, kv_len = attention_window(cache, mask, T, offset)
        return self.block(self.pair_inputs(g, tokens), angles, cache, attend, kv_len, offset)

    # ------------------------------------------------------------------ training
    def unroll(self, g: torch.Tensor, tokens: torch.Tensor, steps: int) -> list[torch.Tensor]:
        """Training-time test: draft `steps` tokens ahead from every position at once.

        g:      [B, L, H] true fused features for positions 0 .. L-1
        tokens: [B, L+steps] the sequence; tokens[:, t+1] follows position t
        Returns output features per step, each [B, L, H]; step s at anchor a predicts the feature of
        position a+s, from which the token at a+s+1 is read.

        Rows of step 1 are the true pairs. A row of step s > 1 at anchor a is the pair (output of step s-1
        at a, token a+s): what the head sees when it drafts its s-th token after position a. It attends to the
        true rows up to a and to its own chain at a, exactly the rows it would see while drafting.
        """
        B, L, _ = g.shape
        anchors = torch.arange(L, device=g.device)
        # Keys: step 1 for every anchor (causal), then steps 2..s at the same anchor only (diagonal).
        causal = torch.ones(L, L, dtype=torch.bool, device=g.device).tril()
        diag = torch.eye(L, dtype=torch.bool, device=g.device)
        keys, values, outs = [], [], []
        feat = g
        for s in range(1, steps + 1):
            x = self.pair_inputs(feat, tokens[:, s:s + L])
            positions = (anchors + s - 1)[None].expand(B, L)
            mask = torch.cat([causal] + [diag] * (s - 1), dim=1)                     # [L, s*L]
            feat, k, v = self.rows(x, positions, keys, values, mask)
            keys.append(k)
            values.append(v)
            outs.append(feat)
        return outs

    def rows(self, x: torch.Tensor, positions: torch.Tensor, keys: list[torch.Tensor],
             values: list[torch.Tensor], mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The block on rows x ([B, T, H]) without a cache, for training. Returns (output, keys, values).

        The rows attend to the earlier rows given as `keys` / `values` and to each other, as `mask`
        ([T, earlier + T]) allows. The returned keys and values of these rows let later rows attend to them.
        """
        B, T, _ = x.shape
        attn = self.block.self_attn
        n_h, n_kv, d = attn.n_heads, attn.n_kv, attn.d
        h = self.block.input_layernorm(x)
        q = attn.q_norm(attn.q_proj(h).view(B, T, n_h, d)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(h).view(B, T, n_kv, d)).transpose(1, 2)
        v = attn.v_proj(h).view(B, T, n_kv, d).transpose(1, 2)
        angles = self.target.rotary.at(positions, x.dtype)
        q, k = rotate(q, angles), rotate(k, angles)
        out = F.scaled_dot_product_attention(q, torch.cat(keys + [k], 2), torch.cat(values + [v], 2),
                                             attn_mask=mask, enable_gqa=True)
        x = x + attn.o_proj(out.transpose(1, 2).reshape(B, T, n_h * d))
        x = x + self.block.mlp(self.block.post_attention_layernorm(x))
        return x, k, v

    @torch.no_grad()
    def start_from_target(self) -> None:
        """Initialise the head as a copy of the target's top, so training starts near the target, not at noise.

        `fuse` passes the high tap straight through, `fc` passes the feature through and ignores the token
        for now, and the block is the target's last block. Training then only learns the difference.
        """
        H = self.target.cfg.hidden_size
        eye = torch.eye(H, device=self.fc.weight.device, dtype=self.fc.weight.dtype)
        self.fuse.weight.zero_()
        self.fuse.weight[:, -H:] = eye                 # the high tap is the last H input columns
        self.fc.weight.zero_()
        self.fc.weight[:, :H] = eye                    # feature first, token embedding second
        self.block.load_state_dict(self.target.layers[-1].state_dict())
        self.norm.weight.copy_(self.target.norm.weight)

    def parameters_owned(self) -> int:
        return sum(p.numel() for p in self.parameters())
