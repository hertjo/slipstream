"""The loss on a random subset of positions estimates the loss on all of them."""
import pytest
import torch

from conftest import PROMPTS
from slipstream.head import Head
from slipstream.train.offline import train_step

pytestmark = pytest.mark.slow


def test_subset_loss_is_the_full_loss_in_expectation(small_fp32, tokenizer, dev):
    torch.manual_seed(0)
    head = Head(small_fp32).to(dev).float()
    head.start_from_target()
    ids = tokenizer(" ".join(PROMPTS) * 2, return_tensors="pt").input_ids.to(dev)
    with torch.no_grad():
        full, _ = train_step(head, small_fp32, ids, 4, 3, "kl", 0.8)
        everything, _ = train_step(head, small_fp32, ids, 4, 3, "kl", 0.8, positions=10_000)
        gen = torch.Generator().manual_seed(1)
        draws = torch.stack([train_step(head, small_fp32, ids, 4, 3, "kl", 0.8, 16, gen)[0] for _ in range(60)])
    assert torch.allclose(full, everything)                      # a subset that is everything changes nothing
    assert draws.std() > 0                                       # the draws really differ
    standard_error = draws.std() / len(draws) ** 0.5
    assert abs(draws.mean() - full) < 4 * standard_error         # and their mean is the full loss
