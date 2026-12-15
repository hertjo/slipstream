"""Does a target fit on this GPU for everything the experiments do with it?

    python -m slipstream.bench.memory --target Qwen/Qwen3-8B --out docs/results/preflight/memory-8b.json

Measures peak GPU memory for (1) loading the target, (2) tree decoding with an untrained head, and
(3) one head training update at several sequence lengths, each with the settings the real runs use.
A step that runs out of memory is recorded as such instead of ending the script.

    python -m slipstream.bench.memory --target Qwen/Qwen3-8B --online --lengths 512 --out online-512.json

With --online it measures what the drift experiment does instead: a head that serves long requests and
is updated between them, with replay. One length per call, so that every length starts from a clean card.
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
from ..train.online import OnlineLearner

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
    ap.add_argument("--online", action="store_true", help="measure serving with updates between requests")
    ap.add_argument("--prompt-tokens", type=int, default=560, help="--online: length of each served prompt")
    ap.add_argument("--cycles", type=int, default=6, help="--online: requests served, each followed by an update")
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
    if a.online:
        report.update(online(target, head, a))
        print(json.dumps(report, indent=1))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1))
        return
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


def online(target: Qwen3, head: Head, a) -> dict:
    """Serve long requests and update the head after each one, as the drift experiment does at its worst.

    Every prompt is longer than the training window, so each kept request fills the window; replay is drawn
    for half of the samples, so the target's replay passes are in the peak too. The update settings are the
    drift experiment's (4 gradient steps of 4 sequences). An update that does not fit is counted, not hidden.
    """
    import tempfile
    dev, length = "cuda", a.lengths[0]
    shape = dict(depth=5, k=4, width=8)
    rows = a.prompt_tokens + 128 + 1 + shape["depth"] * shape["width"]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for _ in range(8):                                 # replay sequences as long as the window allows
            ids = torch.randint(1000, 50000, (64 + length,)).tolist()
            f.write(json.dumps({"prompt": ids[:64], "response": ids[64:]}) + "\n")
    learner = OnlineLearner(head, "replay", replay_rate=0.5, replay_path=Path(f.name), steps=a.steps, loss=a.loss,
                            update_every=1, updates=4, batch=4, max_len=length, positions=a.positions or None)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    decode_peak, decode_s = 0.0, 0.0
    for _ in range(a.cycles):
        prompt = torch.randint(1000, 50000, (a.prompt_tokens,), device=dev)
        drafter = HeadDrafter(head, learner=learner, max_len=rows, **shape)
        res = generate(target, prompt, 128, drafter=drafter, max_len=rows)       # no stop token: all 128
        decode_s += res.seconds
        decode_peak = max(decode_peak, torch.cuda.max_memory_allocated() / GB)
        learner.end_request()                                                    # the update happens here
    events = max(learner.update_events, 1)
    return {"online": {"train_len": length, "steps": a.steps, "loss": a.loss, "positions": a.positions,
                       "prompt_tokens": a.prompt_tokens, "cycles": a.cycles,
                       "longest_request_positions": learner.longest_episode,
                       "decode_peak_gb": round(decode_peak, 2), "update_peak_gb": round(learner.peak_update_gb, 2),
                       "update_base_gb": round(learner.base_update_gb, 2),
                       "updates_out_of_memory": learner.skipped_out_of_memory, "update_events": learner.update_events,
                       "seconds_per_update_event": round(learner.seconds["update"] / events, 2),
                       "replay_target_seconds": round(learner.seconds["replay_target"], 2),
                       "decode_seconds_per_request": round(decode_s / a.cycles, 2)}}


if __name__ == "__main__":
    main()
