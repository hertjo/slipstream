"""Train the draft head on self-distilled data.

The target runs frozen over each sequence; its fused features feed the head, and its next-token
distributions are the labels. Training unrolls the head `steps` tokens ahead from every position at once
(`Head.unroll`), so it learns on exactly the contexts it drafts from.

    python -m slipstream.train.offline --target Qwen/Qwen3-0.6B --data data/chat-0.6b.jsonl --out runs/head-0.6b
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from ..head import Head, HeadConfig
from ..model import Qwen3

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


def divergence(target_logits: torch.Tensor, head_logits: torch.Tensor, loss: str) -> torch.Tensor:
    """Per-position loss between the target's p and the head's q, both from logits ([N, V])."""
    logp = torch.log_softmax(target_logits.float(), -1)
    logq = torch.log_softmax(head_logits.float(), -1)
    if loss == "kl":                                   # forward KL(p || q): cross-entropy on soft labels
        return (logp.exp() * (logp - logq)).sum(-1)
    if loss == "tv":                                   # total variation: what acceptance actually depends on
        return 0.5 * (logp.exp() - logq.exp()).abs().sum(-1)
    raise ValueError(loss)


def sequences(path: Path, max_len: int) -> list[tuple[list[int], int]]:
    """(token ids, index of the first response token), cut to max_len."""
    out = []
    for line in path.open():
        r = json.loads(line)
        ids = (r["prompt"] + r["response"])[:max_len]
        if len(ids) > len(r["prompt"]) + 8:
            out.append((ids, len(r["prompt"])))
    return out


def train_step(head: Head, target: Qwen3, ids: torch.Tensor, start: int, steps: int, loss: str,
               decay: float) -> tuple[torch.Tensor, list[float]]:
    """Loss on one sequence, and per-step top-1 agreement with the target (greedy acceptance at that depth).

    Step s at anchor a predicts token a+s+1 from the target's distribution at position a+s. Only anchors
    whose label falls in the response count: that is where drafting happens.
    """
    T = ids.shape[1]
    L = T - steps                                      # anchors 0 .. L-1 all have a label for every step
    with torch.no_grad():
        out = target(ids, target.new_cache(1, T + 1))
    g = head.features([t[:, :L].float() for t in out.taps], out.hidden[:, :L].float())
    feats = head.unroll(g, ids, steps)
    total, agree = 0.0, []
    for s, h in enumerate(feats, start=1):
        a0 = max(start - s, 0)                         # first anchor whose label is a response token
        p_logits = out.logits[0, a0 + s:L + s]
        q_logits = head.logits(h[0, a0:L])
        total = total + decay ** (s - 1) * divergence(p_logits, q_logits, loss).mean()
        agree.append(float((p_logits.argmax(-1) == q_logits.argmax(-1)).float().mean()))
    return total / sum(decay ** k for k in range(steps)), agree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=3, help="training-time test depth; 1 turns it off")
    ap.add_argument("--loss", default="kl", choices=["kl", "tv"])
    ap.add_argument("--single-layer", action="store_true", help="last hidden state instead of fused taps")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--decay", type=float, default=0.8, help="weight of step s is decay^(s-1)")
    ap.add_argument("--max-len", type=int, default=640)
    ap.add_argument("--accumulate", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    target = Qwen3.load(a.target, dtype=dtype, device=dev)
    for p in target.parameters():
        p.requires_grad_(False)
    head = Head(target, HeadConfig(fused=not a.single_layer)).to(dev).float()
    head.start_from_target()

    data = sequences(a.data, a.max_len)
    held = data[:32]                                   # a slice of the training distribution, for curves
    data = data[32:]
    total_steps = math.ceil(a.epochs * len(data) / a.accumulate)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    def lr_scale(update: int) -> float:
        """Linear warm-up over 50 updates, then a cosine decay to zero."""
        warmup = min(1.0, (update + 1) / 50)
        progress = min(update / total_steps, 1.0)
        return warmup * 0.5 * (1 + math.cos(math.pi * progress))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    a.out.mkdir(parents=True, exist_ok=True)
    log = {"args": {k: str(v) for k, v in vars(a).items()}, "params": head.parameters_owned(), "curve": []}
    print(f"head: {head.parameters_owned() / 1e6:.1f}M parameters, {len(data)} sequences, {total_steps} updates")
    t0, seen = time.time(), 0
    for update in range(total_steps):
        head.train()
        losses = []
        for _ in range(a.accumulate):
            ids, start = data[seen % len(data)]
            if seen % len(data) == 0:
                random.shuffle(data)
            seen += 1
            loss, _ = train_step(head, target, torch.tensor([ids], device=dev), start, a.steps, a.loss, a.decay)
            (loss / a.accumulate).backward()
            losses.append(loss.item())                # a plain number, detached from the graph
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        if update % 25 == 0 or update == total_steps - 1:
            head.eval()
            with torch.no_grad():
                agree = [train_step(head, target, torch.tensor([i], device=dev), s, a.steps, a.loss, a.decay)[1]
                         for i, s in held]
            per_step = [sum(x[k] for x in agree) / len(agree) for k in range(a.steps)]
            row = {"update": update, "loss": sum(losses) / len(losses), "agree": per_step,
                   "seconds": time.time() - t0}
            log["curve"].append(row)
            print(json.dumps(row), flush=True)
            (a.out / "train.json").write_text(json.dumps(log, indent=1))
    save_file({k: v.contiguous() for k, v in head.state_dict().items()}, a.out / "head.safetensors")
    print("saved", a.out / "head.safetensors")


if __name__ == "__main__":
    main()
