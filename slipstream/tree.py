"""Draft trees.

Node 0 is the root: the last token the target produced, not yet in its cache. Every other node is a draft
token whose parent comes earlier in the list, so a tree is a token list plus a parent list, and the target
verifies all of it in one pass with the ancestor mask below.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class Tree:
    tokens: torch.Tensor                     # [N], on the model's device
    parents: list[int]                       # parents[0] == -1; parents[i] < i
    ids: list[int] | None = None             # the tokens as Python ints; pass them to spare a GPU read
    score: list[float] | None = None         # log-probability of each node's path under the draft that grew it
    children: list[list[int]] = field(init=False)
    depth: torch.Tensor | None = field(init=False)   # [N], root at 0
    mask: torch.Tensor | None = field(init=False)    # [N, N] bool, mask[i, j]: j is i or an ancestor of i

    def __post_init__(self):
        n = len(self.parents)
        assert self.parents[0] == -1 and all(0 <= self.parents[i] < i for i in range(1, n))
        if self.ids is None:
            self.ids = self.tokens.tolist()
        self.children = [[] for _ in range(n)]
        for i in range(1, n):
            self.children[self.parents[i]].append(i)
        self._by_token = [{self.ids[c]: c for c in kids} for kids in self.children]
        if n == 1:                           # the root alone (plain decoding) needs neither
            self.mask = self.depth = None
            return
        mask = torch.eye(n, dtype=torch.bool)    # built on the CPU, moved once
        depth = [0] * n
        for i in range(1, n):
            mask[i] |= mask[self.parents[i]]
            depth[i] = depth[self.parents[i]] + 1
        dev = self.tokens.device
        self.mask, self.depth = mask.to(dev), torch.tensor(depth, device=dev)

    def __len__(self) -> int:
        return len(self.parents)

    def child_with_token(self, node: int, token: int) -> int | None:
        return self._by_token[node].get(token)

    @classmethod
    def root(cls, token: int, device) -> "Tree":
        """The tree of plain decoding: nothing drafted."""
        return cls(torch.tensor([token], device=device), [-1], [token])

    @classmethod
    def chain(cls, tokens: torch.Tensor) -> "Tree":
        """A root followed by a single line of drafts."""
        return cls(tokens, [-1] + list(range(len(tokens) - 1)))
