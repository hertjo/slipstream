"""bf16 on CUDA, the configuration the experiments run in.

Two bf16 implementations of the same model never agree to the last bit, so a fixed tolerance would be a
guess. The yardstick here is the reference implementation's own bf16 error: with the fp32 reference as
ground truth, our bf16 logits may be no further from it than the reference's bf16 logits are (with some
slack), and must pick the same top token about as often.
"""
import json
import os
from pathlib import Path

import pytest
import torch

from conftest import PROMPTS, SMALL

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]


def test_bf16_is_as_close_to_fp32_as_the_reference(tokenizer, monkeypatch):
    from transformers import AutoModelForCausalLM

    from slipstream import model as m
    dev = "cuda"
    ids = [tokenizer(p, return_tensors="pt").input_ids.to(dev) for p in PROMPTS]

    def reference(dtype):
        ref = AutoModelForCausalLM.from_pretrained(SMALL, dtype=dtype, token=False).to(dev).eval()
        with torch.no_grad():
            out = [ref(x).logits.float() for x in ids]
        del ref
        return out

    def ours():
        net = m.Qwen3.load(SMALL, dtype=torch.bfloat16, device=dev)
        return [net(x, net.new_cache(1, 256)).logits.float() for x in ids]

    def error(logits, truth):
        worst = max(float((a - b).abs().max()) for a, b in zip(logits, truth))
        same = sum(int((a.argmax(-1) == b.argmax(-1)).sum()) for a, b in zip(logits, truth))
        return worst, same / sum(b.shape[1] for b in truth)

    truth = reference(torch.float32)
    ref_err, ref_top1 = error(reference(torch.bfloat16), truth)
    our_err, our_top1 = error(ours(), truth)

    # For the record: the same without the fp32 detour inside RMSNorm.
    def norm_in_place(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))
    monkeypatch.setattr(m.RMSNorm, "forward", norm_in_place)
    plain_err, plain_top1 = error(ours(), truth)

    report = {"model": SMALL, "reference_bf16": [ref_err, ref_top1], "ours_bf16": [our_err, our_top1],
              "ours_bf16_norm_without_fp32": [plain_err, plain_top1]}
    print(json.dumps(report))
    out = os.environ.get("SLIPSTREAM_REPORT")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, indent=1))

    assert our_err <= 1.5 * ref_err + 0.05
    assert our_top1 >= ref_top1 - 0.02
