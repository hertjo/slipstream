"""Benchmark decoding methods on held-out prompts and write the results as json.

    python -m slipstream.bench.run --target Qwen/Qwen3-0.6B --head runs/head-0.6b-chat \\
        --domains chat --n 20 --out docs/results/mac-0.6b.json

Every method decodes the same prompts in the same order, so speedups are paired per prompt.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from ..decode import generate
from ..device import pick_device
from ..drafters import DraftModel, HeadDrafter
from ..head import Head, HeadConfig
from ..model import Qwen3
from ..train.data import chat_ids, prompts
from .timing import environment, measure, speedup

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

# Drafting shapes compared everywhere: a chain, and a tree with the same number of draft passes.
SHAPES = {"chain": dict(depth=5), "tree": dict(depth=5, k=4, width=8)}


def load_head(target: Qwen3, path: Path) -> Head:
    args = json.loads((path / "train.json").read_text())["args"]
    head = Head(target, HeadConfig(fused=args.get("single_layer") != "True"))
    head.load_state_dict(load_file(path / "head.safetensors"))
    return head.to(device=target.lm_head.weight.device, dtype=target.lm_head.weight.dtype).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--head", type=Path, action="append", default=[], help="a trained head directory; repeatable")
    ap.add_argument("--draft-model", default=None, help="a small model as the classic draft baseline")
    ap.add_argument("--domains", nargs="+", default=["chat"])
    ap.add_argument("--n", type=int, default=20, help="prompts per domain")
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--temperature", type=float, nargs="+", default=[0.0])
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    dev = torch.device(pick_device())
    dtype = getattr(torch, a.dtype)
    tok = AutoTokenizer.from_pretrained(a.target, token=False)
    target = Qwen3.load(a.target, dtype=dtype, device=dev)
    eos = {tok.convert_tokens_to_ids(t) for t in ["<|im_end|>", "<|endoftext|>"]}

    drafters = {}
    if a.draft_model:
        small = Qwen3.load(a.draft_model, dtype=dtype, device=dev)
        for shape, kw in SHAPES.items():
            drafters[f"draft model, {shape}"] = lambda kw=kw: DraftModel(small, **kw)
    for path in a.head:
        head = load_head(target, path)
        for shape, kw in SHAPES.items():
            drafters[f"{path.name}, {shape}"] = lambda head=head, kw=kw: HeadDrafter(head, **kw)

    results = {"environment": environment(dev), "args": {k: str(v) for k, v in vars(a).items()},
               "shapes": SHAPES, "domains": {}}
    if a.out.exists():                              # a rerun after a preemption keeps what is finished
        results["domains"] = json.loads(a.out.read_text())["domains"]
    for domain in a.domains:
        requests = [torch.tensor(chat_ids(tok, p), device=dev) for p in prompts(domain, "test", a.n)]
        for temperature in a.temperature:
            key = f"{domain}, T={temperature:g}"
            if key in results["domains"]:
                print(f"{key}: already measured, skipping")
                continue
            gen = torch.Generator(device=dev).manual_seed(0)

            def run(drafter_factory):
                def one(ids):
                    drafter = drafter_factory() if drafter_factory else None
                    rule = "match"                 # top-k trees and chains: exact at any temperature
                    return generate(target, ids, a.max_new, temperature, drafter, rule, eos, gen)
                return one

            plain = measure("plain", run(None), requests, a.warmup)
            rows = [plain.summary()]
            for name, factory in drafters.items():
                runs = measure(name, run(factory), requests, a.warmup)
                row = runs.summary()
                row.update(speedup(plain, runs))
                rows.append(row)
                print(f"{key:14s} {name:28s} tau {row['tau']:.2f}  {row['tokens_per_s']:6.1f} tok/s  "
                      f"x{row['speedup']:.2f} [{row['ci95'][0]:.2f}, {row['ci95'][1]:.2f}]", flush=True)
            results["domains"][key] = rows
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
