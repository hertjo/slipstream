"""A KV cache that never reallocates.

Keys and values for every layer live in one preallocated buffer per tensor. Each sequence has a committed
length. Rows written past it are pending: a round of drafting may write several passes of them, and they
count for nothing until `commit` (or `gather`, for a tree path) says which to keep. Rejecting a draft is
therefore free; its rows are overwritten by the next round.
"""
from __future__ import annotations

import torch


class KVCache:
    def __init__(self, n_layers: int, batch: int, n_kv_heads: int, head_dim: int, max_len: int,
                 dtype: torch.dtype, device: torch.device | str):
        shape = (n_layers, batch, n_kv_heads, max_len, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.lengths = torch.zeros(batch, dtype=torch.long, device=device)   # committed rows per sequence
        self.max_len = max_len

    @property
    def batch(self) -> int:
        return self.k.shape[1]

    def write(self, layer: int, k: torch.Tensor, v: torch.Tensor, offset: int = 0) -> None:
        """Store the rows of a pass at lengths[b] + offset + 0 .. T-1. k, v: [B, H_kv, T, D].

        `offset` counts the pending rows already written this round (by earlier draft passes), which the
        new rows go after.
        """
        B, _, T, _ = k.shape
        rows = self.lengths[:, None] + offset + torch.arange(T, device=k.device)  # [B, T]
        b = torch.arange(B, device=k.device)[:, None].expand(B, T)
        # Advanced indexing puts the indexed dims first: cache[layer, b, :, rows] is [B, T, H_kv, D].
        self.k[layer, b, :, rows] = k.transpose(1, 2)
        self.v[layer, b, :, rows] = v.transpose(1, 2)

    def view(self, layer: int, kv_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values of one layer up to kv_len, committed and pending alike."""
        return self.k[layer, :, :, :kv_len], self.v[layer, :, :, :kv_len]

    def commit(self, n: torch.Tensor | int) -> None:
        """Keep the first n pending rows of each sequence (a chain, or a path already gathered)."""
        self.lengths += n

    def gather(self, path: torch.Tensor, n: torch.Tensor) -> None:
        """Move the pending rows on an accepted tree path to the front of the pending region, then commit.

        path: [B, P] indices into the pending rows of the last pass, root first; only the first n[b] of
        sequence b are meaningful, the rest is padding. Rows are copied in one shot so a path that reads a
        row another entry writes stays correct.
        """
        B, P = path.shape
        b = torch.arange(B, device=path.device)[:, None].expand(B, P)
        src = self.lengths[:, None] + path
        dst = self.lengths[:, None] + torch.arange(P, device=path.device)
        k = self.k[:, b, :, src]                                                  # [B, P, L, H_kv, D]
        v = self.v[:, b, :, src]                                                  # (read and written alike)
        self.k[:, b, :, dst] = k
        self.v[:, b, :, dst] = v
        self.commit(n)

    def reset(self) -> None:
        self.lengths.zero_()
