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
from safetensors.torch import load_file, save_file

from ..device import pick_device
from ..head import Head, HeadConfig
from ..model import Qwen3

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


def divergence(target_logits: torch.Tensor, head_logits: torch.Tensor, loss: str) -> torch.Tensor:
    """Per-position loss between the target's p and the head's q, both from logits ([N, V])."""
    with torch.no_grad():
        logp = torch.log_softmax(target_logits.float(), -1)
        p = logp.exp()
    z = head_logits.float()
    if loss == "kl":                                   # forward KL(p || q): cross-entropy on soft labels
        # KL = sum p (log p - log q), and with log q = z - logsumexp(z) and sum p = 1 this is
        # logsumexp(z) - sum p z - H(p). The same number, but autograd keeps z and p instead of several
        # vocabulary-sized intermediates, which is what decides whether an 8B target fits in training.
        entropy = -(p * logp).sum(-1)
        return torch.logsumexp(z, -1) - (p * z).sum(-1) - entropy
    if loss == "tv":                                   # total variation: what acceptance actually depends on
        return 0.5 * (p - torch.softmax(z, -1)).abs().sum(-1)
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


POSITIONS = 128   # anchors per unroll step that enter the loss, see train_step


def train_step(head: Head, target: Qwen3, ids: torch.Tensor, start: int, steps: int, loss: str,
               decay: float, positions: int | None = None,
               gen: torch.Generator | None = None) -> tuple[torch.Tensor, list[float]]:
    """Loss on one sequence, and per-step top-1 agreement with the target (greedy acceptance at that depth).

    Step s at anchor a predicts token a+s+1 from the target's distribution at position a+s. Only anchors
    whose label falls in the response count: that is where drafting happens.

    positions: if set, each step's loss and agreement are means over that many anchors drawn uniformly
    without replacement (all of them if there are fewer), a fresh draw per step. The mean over a uniform
    subset is an unbiased estimate of the mean over all anchors, so the expected gradient is unchanged. The
    head still runs on every anchor; only the vocabulary-sized tensors (logits, probabilities, their
    gradients) shrink, and those are what does not fit next to an 8B target on a 24 GB card.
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
        anchors = torch.arange(a0, L, device=ids.device)
        if positions is not None and len(anchors) > positions:
            pick = torch.randperm(len(anchors), generator=gen, device=gen.device if gen else "cpu")[:positions]
            anchors = anchors[pick.to(ids.device)]
        p_logits = out.logits[0, anchors + s]
        q_logits = head.logits(h[0, anchors])
        total = total + decay ** (s - 1) * divergence(p_logits, q_logits, loss).mean()
        agree.append(float((p_logits.argmax(-1) == q_logits.argmax(-1)).float().mean()))
    return total / sum(decay ** k for k in range(steps)), agree


def main(argv: list[str] | None = None):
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
    ap.add_argument("--checkpoint-minutes", type=float, default=10)
    ap.add_argument("--positions", type=int, default=POSITIONS,
                    help="anchors per unroll step in the loss (0: all); curves use the same number")
    ap.add_argument("--max-updates", type=int, default=None, help="stop this call after so many updates")
    ap.add_argument("--init", type=Path, default=None, help="start from a trained head (fine-tuning)")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = pick_device()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    target = Qwen3.load(a.target, dtype=dtype, device=dev)
    for p in target.parameters():
        p.requires_grad_(False)
    if dev == "cuda" and target.embedding_to_cpu():
        print("embedding table kept on the CPU")
    head = Head(target, HeadConfig(fused=not a.single_layer)).to(dev).float()
    positions = a.positions or None
    draws = torch.Generator().manual_seed(a.seed)      # which anchors enter the loss
    head.start_from_target()
    if a.init:
        head.load_state_dict(load_file(a.init / "head.safetensors", device=dev))

    data = sequences(a.data, a.max_len)
    held = data[:32]                                   # a slice of the training distribution, for curves
    data = data[32:]
    total_steps = math.ceil(a.epochs * len(data) / a.accumulate)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)

    # Resume after a preemption: the weights and the position in the data come from the last checkpoint.
    # Adam's moments are not saved (they would triple a checkpoint that has to leave the VM every few
    # minutes), so the learning rate warms up again over 50 updates.
    a.out.mkdir(parents=True, exist_ok=True)
    checkpoint, log_path = a.out / "checkpoint.safetensors", a.out / "train.json"
    log = {"args": {k: str(v) for k, v in vars(a).items()}, "params": head.parameters_owned(), "curve": [],
           "next_update": 0, "resumed_at": []}
    if checkpoint.exists() and log_path.exists():
        log = json.loads(log_path.read_text())
        head.load_state_dict(load_file(checkpoint, device=dev))
        log["resumed_at"].append(log["next_update"])
        print(f"resuming at update {log['next_update']}")
    first = log["next_update"]

    def lr_scale(update: int) -> float:
        """Linear warm-up over 50 updates (again after a resume), then a cosine decay to zero."""
        warmup = min(1.0, (update - first + 1) / 50)
        progress = min(update / total_steps, 1.0)
        return warmup * 0.5 * (1 + math.cos(math.pi * progress))

    orders: dict[int, list[int]] = {}

    def sequence(i: int) -> tuple[list[int], int]:
        """The i-th training sequence: each epoch is its own shuffle, a function of the seed alone,
        so a resumed run sees exactly the data the uninterrupted run would have seen."""
        epoch, k = divmod(i, len(data))
        order = orders.setdefault(epoch, random.Random(a.seed * 1000 + epoch).sample(range(len(data)), len(data)))
        return data[order[k]]

    def save(update_done: int, final: bool = False) -> None:
        state = {k: v.contiguous() for k, v in head.state_dict().items()}
        log["next_update"] = update_done + 1
        save_file(state, a.out / ("head.safetensors" if final else "checkpoint.safetensors"))
        log_path.write_text(json.dumps(log, indent=1))

    print(f"head: {head.parameters_owned() / 1e6:.1f}M parameters, {len(data)} sequences, {total_steps} updates")
    elapsed = log["curve"][-1]["seconds"] if log["curve"] else 0.0
    t0, last_save = time.time() - elapsed, time.time()
    for update in range(first, total_steps):
        for group in opt.param_groups:
            group["lr"] = a.lr * lr_scale(update)
        head.train()
        losses = []
        for k in range(a.accumulate):
            ids, start = sequence(update * a.accumulate + k)
            try:
                loss, _ = train_step(head, target, torch.tensor([ids], device=dev), start, a.steps, a.loss,
                                     a.decay, positions, draws)
                (loss / a.accumulate).backward()
                losses.append(loss.item())            # a plain number, detached from the graph
            except torch.OutOfMemoryError:
                # One sequence too long for the card must not end a run of hours (a resumed run would
                # meet it again). It is skipped and counted, so the log shows how often this happened.
                torch.cuda.empty_cache()
                log["skipped_out_of_memory"] = log.get("skipped_out_of_memory", 0) + 1
        if not losses:
            opt.zero_grad(set_to_none=True)
            continue
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        last = update == total_steps - 1
        stop = a.max_updates is not None and update - first + 1 >= a.max_updates
        if update % 25 == 0 or last or stop:
            head.eval()
            with torch.no_grad():
                probe = torch.Generator().manual_seed(0)       # the same anchors at every evaluation
                agree = [train_step(head, target, torch.tensor([i], device=dev), s, a.steps, a.loss, a.decay,
                                    positions, probe)[1] for i, s in held]
            per_step = [sum(x[k] for x in agree) / len(agree) for k in range(a.steps)]
            row = {"update": update, "loss": sum(losses) / len(losses), "agree": per_step,
                   "seconds": time.time() - t0}
            log["curve"].append(row)
            print(json.dumps(row), flush=True)
            if last or stop or time.time() - last_save > a.checkpoint_minutes * 60:
                save(update, final=last)
                last_save = time.time()
        if stop and not last:
            print(f"stopping after update {update}; run again to continue")
            return
    if first >= total_steps:                           # everything was done before this call
        print("nothing left to train")
    print("saved", a.out / "head.safetensors")


if __name__ == "__main__":
    main()
