"""Drafters: whatever proposes the tree the target verifies."""
from __future__ import annotations

import torch

from . import verify
from .model import Output, Qwen3
from .tree import Tree


class DraftModel:
    """A small model from the same family drafts with its own KV cache.

    The tree grows one level per draft pass. Every node at the frontier gets its k most likely children
    under the draft (or k draws from it, for rejection sampling), and the `width` candidates with the highest
    probability along their whole path become the next frontier. k = width = 1 is the plain chain.

    The draft cache mirrors the target's: committed rows are the tokens before the root. Path nodes at the
    last level were never fed to the draft, so they wait in a backlog and go in front of the next root.
    """

    def __init__(self, model: Qwen3, depth: int = 4, k: int = 1, width: int = 1, sampled: bool = False,
                 max_len: int = 4096):
        self.model, self.depth, self.k, self.width, self.sampled = model, depth, k, width, sampled
        self.cache = model.new_cache(1, max_len)
        self.backlog: list[int] = []
        self.passes = 0

    def start(self, prompt: torch.Tensor) -> None:
        self.cache.reset()
        self.backlog = []
        if len(prompt) > 1:
            self.model(prompt[None, :-1], self.cache)
            self.cache.commit(len(prompt) - 1)

    def propose(self, root: int, temperature: float, gen=None):
        dev = self.cache.k.device
        base = len(self.backlog)                        # pending rows before the root's
        tokens, parents = [root], [-1]
        score = [0.0]                                   # log q along the path
        ancestors = [torch.zeros(base + 1, dtype=torch.bool, device=dev)]
        ancestors[0][:] = True
        frontier = [0]
        q_rows: dict[int, torch.Tensor] = {}
        fed = 0                                         # pending rows written so far this round

        for level in range(self.depth):
            # Feed the frontier (and, on the first level, the backlog in front of the root).
            feed = self.backlog + [tokens[i] for i in frontier] if level == 0 else [tokens[i] for i in frontier]
            P = fed + len(feed)
            mask = torch.zeros(len(feed), P, dtype=torch.bool, device=dev)
            depth = torch.empty(len(feed), dtype=torch.long, device=dev)
            if level == 0:
                mask[:, :] = torch.ones(len(feed), len(feed), dtype=torch.bool, device=dev).tril()
                depth[:] = torch.arange(len(feed), device=dev)
            else:
                for j, node in enumerate(frontier):
                    mask[j, : len(ancestors[node])] = ancestors[node]
                    depth[j] = base + self._level(parents, node)
            out = self.model(torch.tensor([feed], device=dev), self.cache, mask, depth, offset=fed)
            self.passes += 1
            fed = P
            logits = out.logits[0, -len(frontier):]
            q = verify.probs(logits, temperature)
            # Sampled children come from q itself. Picked children follow the draft's own ranking, which
            # at temperature 0 a one-hot q no longer has.
            rank = q if self.sampled else torch.softmax(logits.float(), -1)

            candidates = []
            for j, node in enumerate(frontier):
                q_rows[node] = q[j]
                kids = (torch.multinomial(q[j], self.k, replacement=True, generator=gen) if self.sampled
                        else rank[j].topk(self.k).indices)
                for x in kids.tolist():
                    candidates.append((score[node] + float(rank[j, x].clamp_min(1e-30).log()), node, x))
            candidates.sort(key=lambda c: -c[0])
            frontier = []
            for s, parent, x in candidates[: self.width]:
                node = len(tokens)
                tokens.append(x)
                parents.append(parent)
                score.append(s)
                # A node's row will be written at the next pass, right after everything fed so far.
                row = fed + len(frontier)
                anc = torch.zeros(row + 1, dtype=torch.bool, device=dev)
                anc[: len(ancestors[parent])] = ancestors[parent]
                anc[row] = True
                ancestors.append(anc)
                frontier.append(node)

        self._rows = {node: base + i for i, node in enumerate(range(len(tokens) - len(frontier)))}
        V = q.shape[-1]
        q_all = torch.zeros(len(tokens), V, device=dev)
        for node, row in q_rows.items():
            q_all[node] = row
        return Tree(torch.tensor(tokens, device=dev), parents), q_all

    def accept(self, path: list[int], tree: Tree, target: Output, token: int) -> None:
        # Keep the backlog rows and the path nodes the draft has seen; the rest of the path is backlog.
        seen = [n for n in path if n in self._rows]
        rows = list(range(len(self.backlog))) + [self._rows[n] for n in seen]
        self.cache.gather(torch.tensor([rows], device=self.cache.k.device), len(rows))
        self.backlog = [int(tree.tokens[n]) for n in path if n not in self._rows]

    @staticmethod
    def _level(parents: list[int], node: int) -> int:
        d = 0
        while parents[node] != -1:
            node, d = parents[node], d + 1
        return d
