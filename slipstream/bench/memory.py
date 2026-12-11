"""Does a target fit on this GPU for everything the experiments do with it?

    python -m slipstream.bench.memory --target Qwen/Qwen3-8B --out docs/results/preflight/memory-8b.json

Measures peak GPU memory for (1) loading the target, (2) tree decoding with an untrained head, and
(3) one head training update at several sequence lengths, each with the settings the real runs use.
A step that runs out of memory is recorded as such instead of ending the script.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from ..decode import generate
from ..drafters import HeadDrafter
from ..head import Head
from ..model import Qwen3
from ..train.offline import train_step

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
GB = 2**30


def peak(step) -> dict:
    """Run step() and report the peak memory it needed, or that it did not fit."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        extra = step() or {}
        return {"peak_gb": round(torch.cuda.max_memory_allocated() / GB, 2), **extra}
    except torch.OutOfMemoryError:
        return {"peak_gb": None, "out_of_memory": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=[448, 512, 640])
    ap.add_argument("--steps", type=int, default=5, help="training-time test depth")
    ap.add_argument("--loss", default="kl", choices=["kl", "tv"])
    ap.add_argument("--positions", type=int, default=128, help="anchors per step in the loss (0: all)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = "cuda"
    total = torch.cuda.get_device_properties(0).total_memory / GB

    target = Qwen3.load(a.target, dtype=torch.bfloat16, device=dev)
    for p in target.parameters():
        p.requires_grad_(False)
    report = {"target": a.target, "gpu": torch.cuda.get_device_name(0), "gpu_gb": round(total, 2),
              "tie_word_embeddings": target.cfg.tie_word_embeddings,
              "target_parameters": sum(p.numel() for p in target.parameters()),
              "loaded_gb": round(torch.cuda.memory_allocated() / GB, 2)}

    head = Head(target).to(dev).float()
    head.start_from_target()
    report["head_parameters"] = head.parameters_owned()
    report["embedding_on_cpu"] = target.embedding_to_cpu()
    prompt = torch.randint(1000, 50000, (64,), device=dev)

    def decode():
        fast = Head(target).to(dev, torch.bfloat16)          # decoding uses the head in the target's dtype
        fast.load_state_dict(head.state_dict())
        res = generate(target, prompt, 96, drafter=HeadDrafter(fast.eval(), depth=5, k=4, width=8))
        return {"tokens_per_s": round(len(res.tokens) / res.seconds, 1)}
    report["decode_tree"] = peak(decode)

    opt = torch.optim.AdamW(head.parameters(), lr=1e-5)
    report["train_steps"], report["loss"], report["positions"] = a.steps, a.loss, a.positions
    report["train_update"] = {}
    for length in a.lengths:
        ids = torch.randint(1000, 50000, (1, length), device=dev)

        def update():
            head.train()
            seconds = []
            for _ in range(3):                       # the first one pays for allocation; report the last
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                loss, _ = train_step(head, target, ids, length // 4, a.steps, a.loss, 0.8, a.positions or None)
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                seconds.append(time.perf_counter() - t0)
            return {"seconds_per_sequence": round(seconds[-1], 3)}
        report["train_update"][str(length)] = peak(update)

    print(json.dumps(report, indent=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
