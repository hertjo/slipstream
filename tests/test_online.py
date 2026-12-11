"""Learning from verification changes the head, never the output."""
import pytest
import torch

from conftest import PROMPTS
from slipstream.decode import generate
from slipstream.drafters import HeadDrafter
from slipstream.head import Head
from slipstream.train.online import OnlineLearner, coarse_divergence, top_k_label

pytestmark = pytest.mark.slow
SHAPE = dict(depth=3, k=3, width=4)


@pytest.fixture
def head(small_fp32):
    h = Head(small_fp32).to(next(small_fp32.parameters()).device).float()
    h.start_from_target()
    return h.eval()


def encode(tokenizer, prompt, dev):
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    return torch.tensor(tokenizer(text).input_ids, device=dev)


def test_coarse_divergence_is_exact_when_k_covers_the_vocabulary():
    torch.manual_seed(0)
    p_logits, q_logits = torch.randn(5, 12), torch.randn(5, 12)
    ids, probs = top_k_label(p_logits, 12)
    logp, logq = torch.log_softmax(p_logits, -1), torch.log_softmax(q_logits, -1)
    kl = (logp.exp() * (logp - logq)).sum(-1)
    tv = 0.5 * (logp.exp() - logq.exp()).abs().sum(-1)
    assert torch.allclose(coarse_divergence(q_logits, ids, probs, "kl"), kl, atol=1e-5)
    assert torch.allclose(coarse_divergence(q_logits, ids, probs, "tv"), tv, atol=1e-5)
    # With fewer stored tokens the loss is a lower bound.
    ids, probs = top_k_label(p_logits, 4)
    assert (coarse_divergence(q_logits, ids, probs, "kl") <= kl + 1e-5).all()


def test_learning_changes_the_head_but_not_the_output(small_fp32, head, tokenizer, dev):
    before = head.fc.weight.detach().clone()
    learner = OnlineLearner(head, policy="recent", update_every=1, updates=2, batch=1, lr=1e-4)
    for prompt in PROMPTS:
        ids = encode(tokenizer, prompt, dev)
        plain = generate(small_fp32, ids, 32)
        spec = generate(small_fp32, ids, 32, drafter=HeadDrafter(head, learner=learner, **SHAPE))
        learner.end_request()
        assert spec.tokens == plain.tokens
    assert learner.requests == len(PROMPTS) and learner.losses
    assert (head.fc.weight - before).abs().max() > 0


def test_a_frozen_learner_collects_nothing(small_fp32, head, tokenizer, dev):
    before = head.fc.weight.detach().clone()
    learner = OnlineLearner(head, policy="frozen")
    generate(small_fp32, encode(tokenizer, PROMPTS[0], dev), 16, drafter=HeadDrafter(head, learner=learner, **SHAPE))
    learner.end_request()
    assert not learner.buffer and torch.equal(head.fc.weight, before)


def test_learning_raises_acceptance_on_the_traffic_it_saw(small_fp32, head, tokenizer, dev):
    """An untrained head keeps almost nothing; a few requests of one kind later it keeps more of that kind."""
    requests = [encode(tokenizer, p, dev) for p in PROMPTS]

    def tau():
        runs = [generate(small_fp32, ids, 48, drafter=HeadDrafter(head, **SHAPE)) for ids in requests]
        return sum(len(r.tokens) for r in runs) / sum(len(r.accepted) for r in runs)

    untrained = tau()
    learner = OnlineLearner(head, policy="recent", update_every=1, updates=6, batch=2, lr=3e-4)
    for _ in range(3):
        for ids in requests:
            generate(small_fp32, ids, 48, drafter=HeadDrafter(head, learner=learner, **SHAPE))
            learner.end_request()
    assert learner.losses[-1] < learner.losses[0]
    assert tau() > untrained + 0.2
