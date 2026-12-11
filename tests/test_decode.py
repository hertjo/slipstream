"""Speculative decoding produces the target's output, on a real model pair."""
import pytest
import torch

from conftest import PROMPTS
from slipstream.decode import generate
from slipstream.drafters import DraftModel

pytestmark = pytest.mark.slow

DRAFT = "Qwen/Qwen3-0.6B-Base"     # a different model with the same tokenizer, so drafts are sometimes wrong


@pytest.fixture(scope="module")
def draft(dev):
    from slipstream.model import Qwen3
    return Qwen3.load(DRAFT, dtype=torch.float32, device=dev)


def encode(tokenizer, prompt, dev):
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    return torch.tensor(tokenizer(text).input_ids, device=dev)


SHAPES = {
    "chain": dict(depth=4),
    "tree": dict(depth=4, k=3, width=6),
    "sampled": dict(depth=3, k=2, width=4, sampled=True),
}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_output_is_unchanged(small_fp32, draft, tokenizer, dev, shape, prompt):
    ids = encode(tokenizer, prompt, dev)
    plain = generate(small_fp32, ids, 48)
    rule = "rejection" if SHAPES[shape].get("sampled") else "match"
    spec = generate(small_fp32, ids, 48, drafter=DraftModel(draft, **SHAPES[shape]), rule=rule)
    assert spec.tokens == plain.tokens
    assert spec.tau > 1          # the draft must actually be kept sometimes, or the test proves nothing
