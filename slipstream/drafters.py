"""Drafters: whatever proposes the tree the target verifies.

Both drafters grow trees the same way (`TreeBuilder`) and differ in what they feed per level: the draft
model feeds tokens, the head feeds (feature, token) pairs.
"""
from __future__ import annotations

import torch

from . import verify
from .head import Head
from .model import Output, Qwen3
from .tree import Tree


class TreeBuilder:
    """A tree grown one level per draft pass.

    Every frontier node gets its k most likely children under the draft (or k draws from it, for rejection
    sampling), and the `width` candidates with the highest probability along their whole path become the next
    frontier. k = width = 1 is the plain chain.

    Each node fed to the drafter owns one pending row of its cache. A node sees the rows of its ancestors and
    the `prefix_rows` the round started with (rows that every node may see). All bookkeeping is in Python
    lists; the GPU is read once per level, for the children it proposes.
    """

    def __init__(self, root: int, prefix_rows: int, root_row: int, k: int, width: int, sampled: bool,
                 device: torch.device):
        self.k, self.width, self.sampled, self.dev = k, width, sampled, device
        self.tokens, self.parents, self.level, self.score = [root], [-1], [0], [0.0]
        self.row = {0: root_row}
        self.sees = [list(range(prefix_rows))]             # pending rows each node attends to
        self.frontier = [0]
        self.q: dict[int, torch.Tensor] = {}               # kept only for sampled trees, whose rule needs it

    def expand(self, logits: torch.Tensor, temperature: float, gen, next_row: int) -> None:
        """Take the drafter's logits for the frontier nodes (in order) and grow the next level."""
        if self.sampled:                                   # children are draws from q itself
            q = verify.next_token_probs(logits, temperature)
            kids = torch.multinomial(q, self.k, replacement=True, generator=gen)
            weight = q.gather(1, kids)
            for j, node in enumerate(self.frontier):
                self.q[node] = q[j]
        else:                                              # children are the draft's k most likely tokens
            weight, kids = torch.softmax(logits.float(), -1).topk(self.k, dim=-1)
        kids, logp = kids.tolist(), weight.clamp_min(1e-30).log().tolist()

        candidates = [(self.score[node] + logp[j][i], node, kids[j][i])
                      for j, node in enumerate(self.frontier) for i in range(self.k)]
        candidates.sort(key=lambda c: -c[0])
        self.frontier = []
        for score, parent, token in candidates[: self.width]:
            node = len(self.tokens)
            self.tokens.append(token)
            self.parents.append(parent)
            self.level.append(self.level[parent] + 1)
            self.score.append(score)
            row = next_row + len(self.frontier)            # written by the next pass, in frontier order
            self.row[node] = row
            self.sees.append(self.sees[parent] + [row])
            self.frontier.append(node)

    def frontier_mask(self, pending: int) -> torch.Tensor:
        mask = torch.zeros(len(self.frontier), pending, dtype=torch.bool)       # on the CPU, moved once
        for j, node in enumerate(self.frontier):
            mask[j, self.sees[node]] = True
        return mask.to(self.dev)

    def frontier_tokens(self) -> torch.Tensor:
        return torch.tensor([[self.tokens[node] for node in self.frontier]], device=self.dev)

    def finish(self) -> tuple[Tree, torch.Tensor | None]:
        """The tree, and for sampled trees q: [N, V], the distribution each node's children were drawn from."""
        q_all = None
        if self.q:
            q_all = torch.zeros(len(self.tokens), next(iter(self.q.values())).shape[-1], device=self.dev)
            for node, row in self.q.items():
                q_all[node] = row
        # Leaves at the last level were never fed, so they own no row.
        for node in self.frontier:
            self.row.pop(node, None)
        tree = Tree(torch.tensor(self.tokens, device=self.dev), self.parents, self.tokens, self.score)
        return tree, q_all


class DraftModel:
    """A small model from the same family drafts with its own KV cache.

    The draft cache mirrors the target's: committed rows are the tokens before the root. Path nodes at the
    last level were never fed to the draft, so they wait in a backlog and go in front of the next root.
    """

    def __init__(self, model: Qwen3, depth: int = 4, k: int = 1, width: int = 1, sampled: bool = False,
                 max_len: int = 4096):
        self.model, self.depth, self.k, self.width, self.sampled = model, depth, k, width, sampled
        self.cache = model.new_cache(1, max_len)
        self.backlog: list[int] = []
        self.passes = 0

    def start(self, prompt: torch.Tensor, prefill: Output | None = None) -> None:
        self.cache.reset()
        self.backlog = []
        if len(prompt) > 1:
            self.model(prompt[None, :-1], self.cache)
            self.cache.commit(len(prompt) - 1)

    def propose(self, root: int, temperature: float, gen=None):
        dev = self.cache.k.device
        base = len(self.backlog)
        builder = TreeBuilder(root, base + 1, base, self.k, self.width, self.sampled, dev)
        feed = self.backlog + [root]                       # first pass: the backlog, then the root
        out = self.model(torch.tensor([feed], device=dev), self.cache)
        self.passes += 1
        fed = len(feed)
        builder.expand(out.logits[0, -1:], temperature, gen, fed)
        for _ in range(self.depth - 1):
            nodes = builder.frontier
            depth = torch.tensor([base + builder.level[n] for n in nodes], device=dev)
            out = self.model(builder.frontier_tokens(), self.cache, builder.frontier_mask(fed + len(nodes)),
                             depth, offset=fed)
            self.passes += 1
            fed += len(nodes)
            builder.expand(out.logits[0], temperature, gen, fed)
        self._builder = builder
        return builder.finish()

    def accept(self, path: list[int], tree: Tree, target: Output, token: int) -> None:
        # Keep the backlog rows and the path nodes the draft has seen; the rest of the path is backlog.
        rows = self._builder.row
        keep = list(range(len(self.backlog))) + [rows[n] for n in path if n in rows]
        self.cache.gather([keep])
        self.backlog = [tree.ids[n] for n in path if n not in rows]


class HeadDrafter:
    """The draft head drafts from the target's own features.

    Its cache holds pairs (g_t, x_{t+1}) whose feature came from the target, never from the head: after each
    verification the head is given the target's features along the kept path, feeds them first in the next
    round, and throws away the rows it drafted from its own predictions.
    """

    def __init__(self, head: Head, depth: int = 5, k: int = 1, width: int = 1, sampled: bool = False,
                 max_len: int = 4096, learner=None):
        self.head, self.depth, self.k, self.width, self.sampled = head, depth, k, width, sampled
        self.cache = head.new_cache(1, max_len)
        self.passes = 0
        self.learner = learner                             # an OnlineLearner that reads every verification pass

    def start(self, prompt: torch.Tensor, prefill: Output | None = None) -> None:
        assert prefill is not None and len(prompt) > 1, "the head needs the target's prefill features"
        self.cache.reset()
        self.g = self.head.features(prefill.taps, prefill.hidden)[0]        # [L-1, H] for positions 0..L-2
        self.x = prompt[1:]                                                  # the token after each position
        if self.learner is not None:
            self.learner.begin(prompt, prefill)

    @torch.no_grad()
    def propose(self, root: int, temperature: float, gen=None):
        dev = self.cache.k.device
        n = len(self.x)                                    # true pairs waiting; the last one ends in the root
        out = self.head.draft_pass(self.g[None], self.x[None], self.cache, None,
                                   torch.arange(n, device=dev), offset=0)
        self.passes += 1
        feature = {0: out[0, -1]}                          # the root's output: what comes after the root
        builder = TreeBuilder(root, n, n - 1, self.k, self.width, self.sampled, dev)
        logits = self.head.logits(out[0, -1:])
        builder.expand(logits, temperature, gen, n)
        fed = n
        for _ in range(self.depth - 1):
            nodes = builder.frontier
            g = torch.stack([feature[builder.parents[v]] for v in nodes])[None]
            depth = torch.tensor([n - 1 + builder.level[v] for v in nodes], device=dev)
            out = self.head.draft_pass(g, builder.frontier_tokens(), self.cache,
                                       builder.frontier_mask(fed + len(nodes)), depth, offset=fed)
            self.passes += 1
            fed += len(nodes)
            for j, v in enumerate(nodes):
                feature[v] = out[0, j]
            logits = self.head.logits(out[0])
            builder.expand(logits, temperature, gen, fed)
        return builder.finish()

    @torch.no_grad()
    def accept(self, path: list[int], tree: Tree, target: Output, token: int) -> None:
        self.cache.commit(len(self.x))                     # the true pairs; drafted rows are dropped
        self.g = self.head.features([t[0, path] for t in target.taps], target.hidden[0, path])
        self.x = torch.tensor([tree.ids[v] for v in path[1:]] + [token], device=self.cache.k.device)
        if self.learner is not None:                       # after the hand-over: learning never touches this round
            self.learner.observe(path, tree, target, token)
