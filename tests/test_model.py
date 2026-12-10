"""The hand-written Qwen3 against the reference implementation."""
import pytest
import torch

from conftest import PROMPTS, SMALL

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def reference(dev):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.float32, token=False).to(dev).eval()


@pytest.mark.parametrize("prompt", PROMPTS)
def test_prefill_logits_match(small_fp32, reference, tokenizer, dev, prompt):
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(dev)
    cache = small_fp32.new_cache(1, 512)
    ours = small_fp32(ids, cache).logits
    with torch.no_grad():
        ref = reference(ids).logits
    assert (ours - ref).abs().max() < 2e-3
    assert torch.equal(ours.argmax(-1), ref.argmax(-1))


def test_incremental_equals_prefill(small_fp32, tokenizer, dev):
    """Feeding a prompt in pieces through the cache gives the logits of feeding it at once."""
    ids = tokenizer(PROMPTS[2], return_tensors="pt").input_ids.to(dev)
    whole = small_fp32(ids, small_fp32.new_cache(1, 512)).logits

    cache = small_fp32.new_cache(1, 512)
    pieces = []
    for chunk in ids.split(5, dim=1):
        pieces.append(small_fp32(chunk, cache).logits)
        cache.commit(chunk.shape[1])
    assert (torch.cat(pieces, 1) - whole).abs().max() < 1e-3


def test_rejected_rows_leave_no_trace(small_fp32, tokenizer, dev):
    """Rows written by a pass that is never committed must not change later results."""
    ids = tokenizer(PROMPTS[0], return_tensors="pt").input_ids.to(dev)
    clean = small_fp32.new_cache(1, 512)
    small_fp32(ids, clean)
    clean.commit(ids.shape[1])
    nxt = torch.tensor([[42]], device=dev)
    want = small_fp32(nxt, clean).logits

    dirty = small_fp32.new_cache(1, 512)
    small_fp32(ids, dirty)
    dirty.commit(ids.shape[1])
    small_fp32(torch.randint(0, 1000, (1, 7), device=dev), dirty)    # a draft that gets rejected
    got = small_fp32(nxt, dirty).logits
    assert (got - want).abs().max() < 1e-4


def test_tree_mask_matches_separate_branches(small_fp32, tokenizer, dev):
    """Two branches verified together in one tree pass give each branch's logits on its own."""
    ids = tokenizer(PROMPTS[1], return_tensors="pt").input_ids.to(dev)
    a, b = [11, 12, 13], [21, 22]

    def branch(tokens):
        cache = small_fp32.new_cache(1, 512)
        small_fp32(ids, cache)
        cache.commit(ids.shape[1])
        return small_fp32(torch.tensor([tokens], device=dev), cache).logits[0]

    # Nodes: a0 a1 a2 b0 b1, each sees its own branch only.
    mask = torch.zeros(5, 5, dtype=torch.bool)
    for lo, hi in [(0, 3), (3, 5)]:
        mask[lo:hi, lo:hi] = torch.ones(hi - lo, hi - lo, dtype=torch.bool).tril()
    depth = torch.tensor([0, 1, 2, 0, 1])
    cache = small_fp32.new_cache(1, 512)
    small_fp32(ids, cache)
    cache.commit(ids.shape[1])
    tree = small_fp32(torch.tensor([a + b], device=dev), cache, mask.to(dev), depth.to(dev)).logits[0]
    assert (tree[:3] - branch(a)).abs().max() < 1e-3
    assert (tree[3:] - branch(b)).abs().max() < 1e-3


def test_gather_keeps_a_tree_path(small_fp32, tokenizer, dev):
    """After gathering the second branch of a tree, the cache is as if only that branch had been fed."""
    ids = tokenizer(PROMPTS[3], return_tensors="pt").input_ids.to(dev)
    mask = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 1, 1]], dtype=torch.bool, device=dev)   # x | y -> z
    depth = torch.tensor([0, 0, 1], device=dev)

    cache = small_fp32.new_cache(1, 512)
    small_fp32(ids, cache)
    cache.commit(ids.shape[1])
    small_fp32(torch.tensor([[5, 6, 7]], device=dev), cache, mask, depth)
    cache.gather(torch.tensor([[1, 2]], device=dev), torch.tensor([2], device=dev))
    got = small_fp32(torch.tensor([[99]], device=dev), cache).logits

    ref = small_fp32.new_cache(1, 512)
    small_fp32(torch.cat([ids, torch.tensor([[6, 7]], device=dev)], 1), ref)
    ref.commit(ids.shape[1] + 2)
    want = small_fp32(torch.tensor([[99]], device=dev), ref).logits
    assert (got - want).abs().max() < 1e-3
