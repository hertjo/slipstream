"""Acceptance rules. Each one returns tokens distributed exactly as the target would have sampled them.

Notation follows the write-up: p is the target's next-token distribution, q the draft's. Greedy decoding is
the limit temperature -> 0, where both become one-hot; the same rules then reduce to "accept while the draft
token is the target's argmax", so there is no separate greedy code path.
"""
from __future__ import annotations

import torch

from .tree import Tree


def next_token_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Next-token distributions in fp32. Temperature 0 gives the one-hot argmax."""
    if temperature == 0:
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
    return torch.softmax(logits.float() / temperature, dim=-1)


def sample(p: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """One draw per row of p ([..., V]). Exact for one-hot rows, so greedy needs no special case."""
    flat = p.reshape(-1, p.shape[-1])
    return torch.multinomial(flat, 1, generator=gen).view(p.shape[:-1])


def draws(logits: torch.Tensor, temperature: float, gen: torch.Generator | None = None) -> list[int]:
    """One token from the target per row of logits ([N, V]), as Python ints: the one GPU read of a round.

    At temperature 0 this is the argmax, with no softmax over the vocabulary.
    """
    if temperature == 0:
        return logits.argmax(-1).tolist()
    return sample(next_token_probs(logits, temperature), gen).tolist()


def residual(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """norm(max(0, p - q)): what is left of p after q has been given its chance."""
    r = (p - q).clamp_min(0)
    total = r.sum(-1, keepdim=True)
    # p == q leaves nothing; any choice is then fine because this branch is reached with probability 0.
    return torch.where(total > 0, r / total.clamp_min(1e-30), p)


def chain(p: torch.Tensor, q: torch.Tensor, draft: torch.Tensor, gen: torch.Generator | None = None):
    """Speculative sampling on a chain of drafts, for one sequence.

    p:     [γ+1, V] target distributions after the prefix and after each draft token
    q:     [γ, V]   draft distributions the draft tokens were sampled from
    draft: [γ]      draft tokens
    Returns (n, token): the number of draft tokens kept, and one more token from the target.
    """
    gamma = draft.shape[0]
    idx = torch.arange(gamma, device=draft.device)
    p_x, q_x = p[idx, draft], q[idx, draft]
    u = torch.rand(gamma, device=draft.device, generator=gen)
    # Accept x with probability min(1, p(x)/q(x)), written without a division: u q(x) < p(x).
    # q(x) > 0 because x was drawn from q, and u < 1, so a token the target agrees with is always kept.
    ok = u * q_x < p_x
    n = int(ok.cumprod(0).sum())
    if n == gamma:
        return n, sample(p[gamma], gen)
    return n, sample(residual(p[n], q[n]), gen)


def tree_match(p: torch.Tensor, tree: Tree, gen: torch.Generator | None = None):
    """Draw-and-match on a tree whose children were chosen deterministically (top-k under the draft).

    At each node, draw y from the target; if y is one of the node's children, move to it and repeat,
    otherwise stop and emit y. Every emitted token is a draw from p by construction, so the output is exact
    for any tree. The chance of descending from a node is the target mass its children cover.

    p: [N, V] target distributions after each node. Returns the accepted path (node indices, root first)
    and the token drawn after its last node.
    """
    return walk(tree, sample(p, gen).tolist())


def walk(tree: Tree, y: list[int]):
    """Draw-and-match given the target's draw y[v] at every node v; only the visited ones are used."""
    path, node = [0], 0
    while True:
        child = tree.child_with_token(node, y[node])
        if child is None:
            return path, y[node]
        path.append(child)
        node = child


def tree_rejection(p: torch.Tensor, q: torch.Tensor, tree: Tree, gen: torch.Generator | None = None):
    """Recursive rejection sampling on a tree whose children were drawn i.i.d. from the draft.

    At a node with children x_1 .. x_k ~ q (independently, with replacement), keep a residual r, starting at
    p. Try the children in order: accept x_i with probability min(1, r(x_i)/q(x_i)); on rejection set
    r <- norm(max(0, r - q)). If every child is rejected, emit a draw from r. Each step is an ordinary
    speculative sampling step towards r, so by induction the emitted token is distributed as p.

    p: [N, V] target distributions after each node; q: [N, V] the draft distribution each node's children
    were drawn from. Returns (path, token) like `tree_match`.
    """
    path, node = [0], 0
    while True:
        r = p[node]
        for child in tree.children[node]:
            x = tree.ids[child]
            u = float(torch.rand((), device=p.device, generator=gen))
            if u * float(q[node, x]) < float(r[x]):
                path.append(child)
                node = child
                break
            r = residual(r, q[node])
        else:
            return path, int(sample(r, gen))
