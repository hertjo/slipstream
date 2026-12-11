"""The decode loop.

One loop covers every mode. Each round the drafter proposes a tree rooted at the last token, the target
scores the whole tree in one pass, an acceptance rule keeps a path and adds one more token, and both sides
keep the cache rows of that path. Plain decoding is the same loop with a tree that is only the root.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import torch

from . import verify
from .model import Output, Qwen3
from .tree import Tree


class Drafter(Protocol):
    def start(self, prompt: torch.Tensor, prefill: Output | None) -> None:
        """Take the prompt; every token but the last is history, the last is the first root.

        `prefill` is the target's pass over that history, for drafters that read the target's features.
        """

    def propose(self, root: int, temperature: float, gen: torch.Generator | None) -> tuple[Tree, torch.Tensor]:
        """A tree rooted at `root`, and q: [N, V], the distribution each node's children came from."""

    def accept(self, path: list[int], tree: Tree, target: Output, token: int) -> None:
        """The target kept `path` (node indices, root first) and drew `token` after it.

        `target` is the verification pass, for drafters that read the target's features.
        """


@dataclass
class Result:
    tokens: list[int]
    accepted: list[int] = field(default_factory=list)   # tokens produced per target pass
    seconds: float = 0.0

    @property
    def tau(self) -> float:
        """Mean tokens per target pass: 1 for plain decoding, higher when drafts are kept."""
        return sum(self.accepted) / max(len(self.accepted), 1)


@dataclass
class Round:
    """One target pass, for a caller that watches decoding: what was proposed, kept and written."""
    tokens: list[int]            # written this round, in order
    drafted: list[bool]          # per written token: a kept guess, or the target's own token
    tree: Tree                   # the proposal the target scored; only the root in plain decoding
    path: list[int]              # kept nodes, root first
    token: int                   # the target's token after the path
    seconds: float               # wall time of the round, drafting included


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def generate(target: Qwen3, prompt: torch.Tensor, max_new: int, temperature: float = 0.0,
             drafter: Drafter | None = None, rule: str = "match", stop: set[int] = frozenset(),
             gen: torch.Generator | None = None, max_len: int = 4096,
             on_round: Callable[[Round], bool | None] | None = None) -> Result:
    """Generate up to max_new tokens after prompt ([L] token ids).

    rule: "match" for trees whose children were picked deterministically (top-k), "rejection" for trees
    whose children were drawn from q. Both are exact; they differ in how often a draft is kept.

    on_round: called after every target pass with what it proposed, kept and produced (a `Round`).
    Returning True ends generation.
    """
    dev = prompt.device
    cache = target.new_cache(1, max_len)
    prefill = None
    if len(prompt) > 1:
        prefill = target(prompt[None, :-1], cache)
        cache.commit(len(prompt) - 1)
    if drafter is not None:
        drafter.start(prompt, prefill)
    # The clock starts after the prompt is read: results are decode speed, and prefill is the same for all.
    root = int(prompt[-1])
    out = Result(tokens=[])
    sync(dev)
    t0 = time.perf_counter()

    while len(out.tokens) < max_new:
        round_start = time.perf_counter()
        if drafter is None:
            tree, q = Tree(torch.tensor([root], device=dev), [-1]), None
        else:
            tree, q = drafter.propose(root, temperature, gen)
        scored = target(tree.tokens[None], cache, tree.mask, tree.depth)
        p = verify.next_token_probs(scored.logits[0], temperature)

        if rule == "rejection" and q is not None:
            if all(len(c) <= 1 for c in tree.children):                 # a chain: the vectorised rule
                n, token = verify.chain(p, q[:-1], tree.tokens[1:], gen)
                path, token = list(range(n + 1)), int(token)
            else:
                path, token = verify.tree_rejection(p, q, tree, gen)
        else:
            path, token = verify.tree_match(p, tree, gen)

        cache.gather(torch.tensor([path], device=dev), len(path))
        if drafter is not None:
            drafter.accept(path, tree, scored, token)
        new = [int(tree.tokens[i]) for i in path[1:]] + [token]
        out.accepted.append(len(new))
        emitted = 0
        for t in new:
            out.tokens.append(t)
            emitted += 1
            if t in stop or len(out.tokens) == max_new:
                break
        halt = False
        if on_round is not None:
            # Every token of a round but the last was drafted; the last is the target's own.
            drafted = [i < len(new) - 1 for i in range(emitted)]
            halt = on_round(Round(new[:emitted], drafted, tree, path, token, time.perf_counter() - round_start))
        if out.tokens[-1] in stop or halt:
            break
        root = token

    sync(dev)
    out.seconds = time.perf_counter() - t0
    return out
