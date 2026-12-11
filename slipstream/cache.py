"""A KV cache that never reallocates.

Keys and values for every layer live in one preallocated buffer per tensor. Each sequence has a committed
length. Rows written past it are pending: a round of drafting may write several passes of them, and they
count for nothing until `commit` (or `gather`, for a tree path) says which to keep. Rejecting a draft is
therefore free; its rows are overwritten by the next round.

The lengths are plain Python ints. Reading them never waits for the GPU, which a tensor of lengths would
make every pass do.
"""
from __future__ import annotations

import torch


class KVCache:
    def __init__(self, n_layers: int, batch: int, n_kv_heads: int, head_dim: int, max_len: int,
                 dtype: torch.dtype, device: torch.device | str):
        shape = (n_layers, batch, n_kv_heads, max_len, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.lengths = [0] * batch              # committed rows per sequence
        self.max_len = max_len

    @property
    def batch(self) -> int:
        return len(self.lengths)

    @property
    def aligned(self) -> bool:
        """All sequences have the same committed length (always true for one sequence)."""
        return min(self.lengths) == max(self.lengths)

    def starts(self) -> int | torch.Tensor:
        """The position of the first pending row: one int when aligned, else a [B, 1] tensor."""
        if self.aligned:
            return self.lengths[0]
        return torch.tensor(self.lengths, device=self.k.device)[:, None]

    def write(self, layer: int, k: torch.Tensor, v: torch.Tensor, offset: int = 0) -> None:
        """Store the rows of a pass at lengths[b] + offset + 0 .. T-1. k, v: [B, H_kv, T, D].

        `offset` counts the pending rows already written this round (by earlier draft passes), which the
        new rows go after.
        """
        T = k.shape[2]
        if self.aligned:                        # one slice assignment, no index tensors to build
            start = self.lengths[0] + offset
            self.k[layer, :, :, start:start + T] = k
            self.v[layer, :, :, start:start + T] = v
            return
        for b, length in enumerate(self.lengths):
            start = length + offset
            self.k[layer, b, :, start:start + T] = k[b]
            self.v[layer, b, :, start:start + T] = v[b]

    def view(self, layer: int, kv_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values of one layer up to kv_len, committed and pending alike."""
        return self.k[layer, :, :, :kv_len], self.v[layer, :, :, :kv_len]

    def commit(self, n: int | list[int]) -> None:
        """Keep the first n pending rows of each sequence (a chain, or a path already gathered)."""
        counts = [n] * self.batch if isinstance(n, int) else n
        self.lengths = [length + c for length, c in zip(self.lengths, counts)]

    def gather(self, paths: list[list[int]]) -> None:
        """Keep the pending rows on an accepted tree path: move them to the front, in order, and commit.

        paths[b] lists pending-row indices of sequence b, root first. A chain's path is 0, 1, 2, ..., whose
        rows already sit where they belong, so only the rows after the first out-of-place entry are copied.
        """
        for b, path in enumerate(paths):
            keep = next((i for i, row in enumerate(path) if row != i), len(path))   # rows already in place
            if keep < len(path):
                start = self.lengths[b]
                src = torch.tensor(path[keep:], device=self.k.device) + start
                dst = slice(start + keep, start + len(path))
                # Indexing with a tensor copies the rows out before any are written, so a path may read a
                # row that another of its entries overwrites.
                for buffer in (self.k[:, b], self.v[:, b]):       # views: [layers, H_kv, max_len, D]
                    buffer[:, :, dst] = buffer[:, :, src]
        self.commit([len(path) for path in paths])

    def reset(self) -> None:
        self.lengths = [0] * self.batch
