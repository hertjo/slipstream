"""The acceptance rules preserve the target distribution exactly.

A toy language model makes this checkable: next-token tables p(y | x) and q(y | x) over a small vocabulary.
Sequences are generated through each rule, and the joint distribution of the first L tokens is compared
with the exact one, prod_i p(x_i | x_{i-1}), by a chi-squared test. Each test also runs a deliberately
broken rule and requires the same test to reject it, so a pass means something.
"""
import itertools

import numpy as np
import pytest
import torch
from scipy.stats import chisquare

from slipstream import verify
from slipstream.tree import Tree

V, L, N = 6, 2, 30_000            # vocabulary, tokens per sample, samples


def tables(seed: int):
    torch.manual_seed(seed)        # Dirichlet draws from the global generator
    p = torch.distributions.Dirichlet(torch.full((V,), 0.7)).sample((V,))
    # A draft that agrees with the target only partly: a mix of p and an unrelated table.
    other = torch.distributions.Dirichlet(torch.full((V,), 0.7)).sample((V,))
    q = 0.5 * p + 0.5 * other
    return p, q, torch.Generator().manual_seed(seed)


def exact(p: torch.Tensor, start: int) -> np.ndarray:
    out = np.zeros(V**L)
    for i, seq in enumerate(itertools.product(range(V), repeat=L)):
        prob, prev = 1.0, start
        for x in seq:
            prob *= float(p[prev, x])
            prev = x
        out[i] = prob
    return out


def histogram(samples: list[tuple[int, ...]]) -> np.ndarray:
    counts = np.zeros(V**L)
    for s in samples:
        counts[np.ravel_multi_index(s, (V,) * L)] += 1
    return counts


def pvalue(samples, p, start):
    probs = exact(p.double(), start)
    expected = probs / probs.sum() * len(samples)     # the fp32 tables sum to 1 only up to rounding
    return chisquare(histogram(samples), expected).pvalue


def run_chain(p, q, g, gamma=3, start=0):
    out = []
    for _ in range(N):
        seq = [start]
        while len(seq) <= L:
            cur, draft, qs = seq[-1], [], []
            for _ in range(gamma):
                qs.append(q[cur if not draft else draft[-1]])
                draft.append(int(torch.multinomial(qs[-1], 1, generator=g)))
            ps = p[torch.tensor([cur] + draft)]
            n, t = verify.chain(ps, torch.stack(qs), torch.tensor(draft), g)
            seq += draft[:n] + [int(t)]
        out.append(tuple(seq[1:L + 1]))
    return out


def run_tree(p, q, g, rule, iid: bool, k=3, start=0):
    """Trees of depth 2 with k children per node, built by top-k (deterministic) or i.i.d. draws from q."""
    out = []
    for _ in range(N):
        seq = [start]
        while len(seq) <= L:
            tokens, parents = [seq[-1]], [-1]
            for parent_depth in range(2):
                for node in [i for i in range(len(tokens)) if _depth(parents, i) == parent_depth]:
                    dist = q[tokens[node]]
                    kids = (torch.multinomial(dist, k, replacement=True, generator=g) if iid
                            else dist.topk(k).indices)
                    for x in kids.tolist():
                        tokens.append(x)
                        parents.append(node)
            tree = Tree(torch.tensor(tokens), parents)
            ps = p[tree.tokens]
            path, t = rule(ps, q[tree.tokens], tree, g) if iid else rule(ps, tree, g)
            seq += [tokens[i] for i in path[1:]] + [int(t)]
        out.append(tuple(seq[1:L + 1]))
    return out


def _depth(parents, i):
    d = 0
    while parents[i] != -1:
        i, d = parents[i], d + 1
    return d


@pytest.fixture
def broken(monkeypatch):
    """Resample from p itself after a rejection instead of from the residual: biased towards q."""
    monkeypatch.setattr(verify, "residual", lambda p, q: p)


def test_chain_is_exact():
    p, q, g = tables(0)
    assert pvalue(run_chain(p, q, g), p, 0) > 1e-3


def test_chain_test_detects_a_broken_rule(broken):
    p, q, g = tables(0)
    assert pvalue(run_chain(p, q, g), p, 0) < 1e-6


def test_tree_rejection_is_exact():
    p, q, g = tables(1)
    assert pvalue(run_tree(p, q, g, verify.tree_rejection, iid=True), p, 0) > 1e-3


def test_tree_rejection_test_detects_a_broken_rule(broken):
    p, q, g = tables(1)
    assert pvalue(run_tree(p, q, g, verify.tree_rejection, iid=True), p, 0) < 1e-6


def test_tree_match_is_exact():
    p, q, g = tables(2)
    assert pvalue(run_tree(p, q, g, verify.tree_match, iid=False), p, 0) > 1e-3


def test_acceptance_rate_is_one_minus_total_variation():
    """A single draft is accepted with probability sum_x min(p(x), q(x)) = 1 - TV(p, q)."""
    p, q, g = tables(3)
    pr, qr = p[0], q[0]
    hits = 0
    for _ in range(N):
        x = torch.multinomial(qr, 1, generator=g)
        n, _ = verify.chain(torch.stack([pr, pr]), qr[None], x, g)
        hits += n
    alpha = float(torch.minimum(pr, qr).sum())
    se = (alpha * (1 - alpha) / N) ** 0.5
    assert abs(hits / N - alpha) < 4 * se


def test_greedy_is_the_zero_temperature_limit():
    """At temperature 0 a draft is kept exactly when it is the target's argmax."""
    logits_p = torch.tensor([[0.1, 3.0, 0.2], [2.0, 0.0, 0.1]])
    p = verify.next_token_probs(logits_p, 0)
    q = verify.next_token_probs(torch.tensor([[0.0, 5.0, 0.0]]), 0)
    assert verify.chain(p, q, torch.tensor([1]))[0] == 1          # draft 1 is the argmax: kept
    q_wrong = verify.next_token_probs(torch.tensor([[5.0, 0.0, 0.0]]), 0)
    n, t = verify.chain(p, q_wrong, torch.tensor([0]))
    assert n == 0 and int(t) == 1                                  # rejected, replaced by the argmax
