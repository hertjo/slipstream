"""The head trains on exactly the contexts it drafts from."""
import pytest
import torch

from conftest import PROMPTS
from slipstream.head import Head, HeadConfig

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def head(small_fp32):
    torch.manual_seed(0)
    h = Head(small_fp32, HeadConfig()).to(next(small_fp32.parameters()).device)
    for p in h.parameters():                     # untrained but not degenerate: random, like at step 0
        torch.nn.init.normal_(p, std=0.02) if p.dim() > 1 else torch.nn.init.ones_(p)
    return h.eval()


def close(a, b):
    """Equal up to fp32 rounding, relative to the size of the feature."""
    return (a - b).abs().max() <= 1e-5 * b.abs().max()


def test_unroll_matches_step_by_step_drafting(small_fp32, head, tokenizer, dev):
    ids = tokenizer(PROMPTS[2], return_tensors="pt").input_ids.to(dev)
    L, steps = ids.shape[1] - 3, 3
    target = small_fp32(ids, small_fp32.new_cache(1, 512))
    g = head.features([t[:, :L] for t in target.taps], target.hidden[:, :L])
    with torch.no_grad():
        unrolled = head.unroll(g, ids, steps)                 # each [1, L, H]

    for anchor in [0, 5, L - 1]:
        cache = head.new_cache(1, 512)
        n = anchor + 1
        # True pairs (g_t, x_{t+1}) for t = 0 .. anchor, causal.
        out = head.draft_pass(g[:, :n], ids[:, 1:n + 1], cache, torch.ones(n, n, dtype=torch.bool, device=dev).tril(),
                        torch.arange(n, device=dev), offset=0)
        feat, fed = out[:, -1:], n
        assert close(feat[0, 0], unrolled[0][0, anchor])
        for s in range(2, steps + 1):
            # Pair (own output, token anchor+s): sees every row written so far, as a drafted chain does.
            out = head.draft_pass(feat, ids[:, anchor + s:anchor + s + 1], cache,
                            torch.ones(1, fed + 1, dtype=torch.bool, device=dev),
                            torch.tensor([anchor + s - 1], device=dev), offset=fed)
            feat, fed = out, fed + 1
            assert close(feat[0, 0], unrolled[s - 1][0, anchor]), (anchor, s)


@pytest.mark.parametrize("shape", [dict(depth=4), dict(depth=3, k=3, width=5)])
def test_head_drafting_leaves_greedy_output_unchanged(small_fp32, head, tokenizer, dev, shape):
    """Exactness comes from verification, not from the head: even an untrained head changes nothing."""
    from slipstream.decode import generate
    from slipstream.drafters import HeadDrafter
    for prompt in PROMPTS[:2]:
        ids = tokenizer(prompt, return_tensors="pt").input_ids[0].to(dev)
        plain = generate(small_fp32, ids, 40)
        spec = generate(small_fp32, ids, 40, drafter=HeadDrafter(head, **shape))
        assert spec.tokens == plain.tokens
