"""Sampling with a real model pair: speculative decoding draws from the same distribution as plain decoding.

The first three tokens of a reply are sampled many times with and without drafting, and a chi-squared test
compares how often each three-token opening occurs. A control that keeps every draft unchecked has to fail
the same test, which shows the test can tell the two models apart at this sample size.

Slow (thousands of short generations), so it runs where SLIPSTREAM_SAMPLES is set, which the GPU checks do.
"""
import os
from collections import Counter

import pytest
import torch
from scipy.stats import chi2_contingency

from slipstream import verify
from slipstream.decode import generate
from slipstream.drafters import DraftModel

SAMPLES = int(os.environ.get("SLIPSTREAM_SAMPLES", 0))
pytestmark = [pytest.mark.slow, pytest.mark.skipif(SAMPLES == 0, reason="set SLIPSTREAM_SAMPLES (e.g. 1500)")]

DRAFT = "Qwen/Qwen3-0.6B-Base"
PROMPT = "Name one animal."                        # many plausible openings, so the distribution has width


@pytest.fixture(scope="module")
def draft(dev):
    from slipstream.model import Qwen3
    return Qwen3.load(DRAFT, dtype=torch.float32, device=dev)


@pytest.fixture(scope="module")
def prompt(tokenizer, dev):
    text = tokenizer.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    return torch.tensor(tokenizer(text).input_ids, device=dev)


def openings(target, prompt, dev, seed, drafter=None, rule="match") -> Counter:
    gen = torch.Generator(device=dev).manual_seed(seed)
    counts = Counter()
    for _ in range(SAMPLES):
        made = drafter() if drafter else None
        counts[tuple(generate(target, prompt, 3, 1.0, made, rule, gen=gen).tokens)] += 1
    return counts


def same_distribution(a: Counter, b: Counter) -> float:
    """p-value of a chi-squared test on the 15 most common openings and one bin for the rest."""
    top = [k for k, _ in (a + b).most_common(15)]
    rows = [[c[k] for k in top] + [sum(c.values()) - sum(c[k] for k in top)] for c in (a, b)]
    keep = [j for j in range(len(rows[0])) if rows[0][j] + rows[1][j] > 0]
    return chi2_contingency([[r[j] for j in keep] for r in rows]).pvalue


@pytest.fixture(scope="module")
def plain(small_fp32, prompt, dev):
    return openings(small_fp32, prompt, dev, seed=0)


def test_two_plain_runs_agree(small_fp32, prompt, dev, plain):
    """The test's own noise floor: plain against plain with another seed."""
    assert same_distribution(plain, openings(small_fp32, prompt, dev, seed=1)) > 1e-3


def test_sampled_chain_matches_plain(small_fp32, draft, prompt, dev, plain):
    spec = openings(small_fp32, prompt, dev, 2, lambda: DraftModel(draft, depth=3, sampled=True), "rejection")
    assert same_distribution(plain, spec) > 1e-3


def test_top_k_tree_matches_plain(small_fp32, draft, prompt, dev, plain):
    spec = openings(small_fp32, prompt, dev, 3, lambda: DraftModel(draft, depth=3, k=3, width=4), "match")
    assert same_distribution(plain, spec) > 1e-3


def test_unchecked_drafts_are_caught(small_fp32, draft, prompt, dev, plain, monkeypatch):
    """Control: keep every draft without asking the target. The output then follows the draft model."""
    def accept_everything(p, q, drafted, gen=None):
        return len(drafted), verify.sample(p[len(drafted)], gen)
    monkeypatch.setattr(verify, "chain", accept_everything)
    spec = openings(small_fp32, prompt, dev, 4, lambda: DraftModel(draft, depth=3, sampled=True), "rejection")
    assert same_distribution(plain, spec) < 1e-6
