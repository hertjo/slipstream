"""The drift stream: serve requests whose kind changes, and watch what the draft head keeps.

    python -m slipstream.bench.drift --target Qwen/Qwen3-0.6B --head runs/head-0.6b-chat-20k \\
        --replay data/chat-0.6b-20k.jsonl --phases chat code medical chat --n 60 --out docs/results/e4-dev.json

Every policy serves the same requests in the same order, starting from the same head. The server is never
told where a phase ends. Between phases a fixed set of held-out chat prompts is decoded with learning off,
to see what the head still knows about the traffic it was trained for.

The result file is rewritten after every finished (policy, seed) pass, and a rerun with the same arguments
skips the passes it already holds, so a preempted run loses at most the pass it was in.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from ..decode import generate
from ..device import pick_device
from ..drafters import HeadDrafter
from ..model import Qwen3
from ..train.data import chat_ids, prompts
from ..train.online import POLICIES, OnlineLearner
from .run import SHAPES, load_head
from .timing import environment

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


def build_stream(tok, phases: list[str], lengths: list[int], probe: int, seed: int, dev):
    """Requests per phase, and the chat probe set. A domain that appears twice gets different prompts."""
    need = {d: sum(n for p, n in zip(phases, lengths) if p == d) for d in set(phases)}
    need["chat"] = need.get("chat", 0) + probe
    pool = {d: prompts(d, "test", count, seed) for d, count in need.items()}
    for d, count in need.items():
        assert len(pool[d]) == count, f"only {len(pool[d])} held-out {d} prompts, need {count}"

    def encode(text):
        return torch.tensor(chat_ids(tok, text), device=dev)

    probe_set = [encode(t) for t in pool["chat"][:probe]]
    pool["chat"] = pool["chat"][probe:]
    stream = []
    for domain, n in zip(phases, lengths):
        stream.append([encode(t) for t in pool[domain][:n]])
        pool[domain] = pool[domain][n:]
    return stream, probe_set


def resume(out: Path, args: dict) -> list[dict]:
    """The finished passes of an earlier run into `out`, if it was started with the same arguments."""
    if not out.exists():
        return []
    earlier = json.loads(out.read_text())
    if earlier.get("args") != args:
        raise SystemExit(f"{out} holds a run with other arguments; move it away or pass another --out")
    return earlier["runs"]


def pooled_tau(rows: list[dict]) -> float:
    return sum(r["tokens"] for r in rows) / max(sum(r["passes"] for r in rows), 1)


def recovery(rows: list[dict], window: int) -> dict:
    """Requests until the moving average of tau is within 10% of the phase's steady state.

    The steady state is the pooled tau over the last third of the phase. `requests` is None when the phase
    never settles within its length.
    """
    steady = pooled_tau(rows[-max(len(rows) // 3, 1):])
    taus = np.array([r["tokens"] / r["passes"] for r in rows])
    for start in range(len(rows) - window + 1):
        if abs(taus[start:start + window].mean() - steady) <= 0.1 * steady:
            return {"steady_tau": steady, "requests": start}
    return {"steady_tau": steady, "requests": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--replay", type=Path, default=None, help="the head's training file, for the replay policy")
    ap.add_argument("--phases", nargs="+", default=["chat", "code", "medical", "chat"])
    ap.add_argument("--n", type=int, default=60, help="requests per phase")
    ap.add_argument("--lengths", type=int, nargs="+", default=None, help="requests of each phase, if they differ")
    ap.add_argument("--probe", type=int, default=12, help="held-out chat prompts for the forgetting probe")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--policies", nargs="+", default=list(POLICIES), choices=POLICIES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--shape", default="tree", choices=list(SHAPES))
    ap.add_argument("--window", type=int, default=8, help="moving-average window for the recovery time")
    ap.add_argument("--replay-rate", type=float, default=0.3)
    ap.add_argument("--buffer", type=int, default=32, help="requests the learner remembers")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--update-every", type=int, default=4)
    ap.add_argument("--updates", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--loss", default="kl", choices=["kl", "tv"])
    ap.add_argument("--steps", type=int, default=3, help="unroll depth of an update; use the head's training depth")
    ap.add_argument("--positions", type=int, default=128, help="rows per unroll step in an update's loss (0: all)")
    ap.add_argument("--train-len", type=int, default=640, help="longest sequence an update trains on, in tokens")
    ap.add_argument("--fail-on-skipped", action="store_true",
                    help="stop with an error as soon as an update does not fit in memory")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    lengths = a.lengths or [a.n] * len(a.phases)
    assert len(lengths) == len(a.phases), "--lengths needs one number per phase"
    from transformers import AutoTokenizer
    dev = torch.device(pick_device())
    tok = AutoTokenizer.from_pretrained(a.target, token=False)
    target = Qwen3.load(a.target, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32, device=dev)
    eos = {tok.convert_tokens_to_ids(t) for t in ["<|im_end|>", "<|endoftext|>"]}
    shape = SHAPES[a.shape]
    # A head that learns needs its gradients and Adam's moments on the card. Next to a large target that
    # only fits with the embedding table on the CPU, and then every policy decodes that way, frozen included.
    embedding_on_cpu = dev.type == "cuda" and target.embedding_to_cpu()

    # The most pending rows one round writes: the root and every node the tree may hold.
    round_rows = 1 + shape["depth"] * max(shape["k"], shape["width"])

    def serve(head, ids, learner=None) -> dict:
        # Caches sized for this request, not for the longest context the engine allows: next to a large
        # target the difference is memory the learner's updates need.
        rows = len(ids) + a.max_new + round_rows
        drafter = HeadDrafter(head, learner=learner, max_len=rows, **shape)
        res = generate(target, ids, a.max_new, 0.0, drafter, "match", eos, max_len=rows)
        return {"tokens": len(res.tokens), "passes": len(res.accepted), "decode_s": res.seconds}

    # What decides the numbers. The policies and seeds asked for may differ between a run and its rerun.
    args = {k: str(v) for k, v in vars(a).items() if k not in ("policies", "seeds", "out")}
    results = {"environment": environment(dev), "args": args, "shape": shape,
               "embedding_on_cpu": embedding_on_cpu, "runs": resume(a.out, args),
               "card_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if dev.type == "cuda" else None}
    done = {(r["policy"], r["seed"]) for r in results["runs"]}
    for seed in a.seeds:
        stream, probe_set = build_stream(tok, a.phases, lengths, a.probe, seed, dev)
        for policy in a.policies:
            if (policy, seed) in done:
                print(f"seed {seed} {policy:7s} already in {a.out}, skipped", flush=True)
                continue
            torch.manual_seed(seed)
            head = load_head(target, a.head).float()                   # every policy starts from the same head
            learner = OnlineLearner(head, policy, a.buffer, a.replay_rate, a.replay, lr=a.lr, loss=a.loss,
                                    update_every=a.update_every, updates=a.updates, batch=a.batch, max_len=a.train_len,
                                    seed=seed, steps=a.steps, positions=a.positions or None)

            def probe() -> float:
                return pooled_tau([serve(head, ids) for ids in probe_set])

            run = {"policy": policy, "seed": seed, "commit": results["environment"]["commit"], "requests": [],
                   "probe_tau": [probe()], "phases": []}
            for index, (domain, requests) in enumerate(zip(a.phases, stream)):
                rows = []
                for ids in requests:
                    spent = dict(learner.seconds)
                    row = serve(head, ids, learner)
                    learner.end_request()                              # updates happen here, between requests
                    if a.fail_on_skipped and learner.skipped_out_of_memory:
                        # Stop before the pass is written: a pass in which some updates silently did not
                        # happen must not be kept as a result and skipped on the next run.
                        raise SystemExit(f"an update did not fit in memory (request {len(rows) + 1} of "
                                         f"phase {index}, {policy}, seed {seed}): {learner.out_of_memory_note}")
                    row.update(phase=index, domain=domain,
                               **{k + "_s": learner.seconds[k] - spent[k] for k in spent})
                    rows.append(row)
                # A frozen head answers the probe the same way every time.
                run["probe_tau"].append(run["probe_tau"][0] if policy == "frozen" else probe())
                run["requests"] += rows
                phase = {"domain": domain, "tau": pooled_tau(rows), "tau_first_10": pooled_tau(rows[:10]),
                         **recovery(rows, a.window)}
                run["phases"].append(phase)
                print(f"seed {seed} {policy:7s} phase {index} {domain:8s} tau {phase['tau']:.2f} "
                      f"(first 10: {phase['tau_first_10']:.2f}, steady {phase['steady_tau']:.2f}, settled after "
                      f"{phase['requests']})  chat probe {run['probe_tau'][-1]:.2f}", flush=True)
            decode = sum(r["decode_s"] for r in run["requests"])
            run["seconds"] = {"decode": decode, **learner.seconds}
            run["updates_skipped_out_of_memory"] = learner.skipped_out_of_memory
            run["update_events"] = learner.update_events
            run["peak_update_gb"] = round(learner.peak_update_gb, 2)
            run["base_update_gb"] = round(learner.base_update_gb, 2)
            run["longest_request_positions"] = learner.longest_episode
            # Collecting happens inside decoding and is part of decode seconds; updates and replay are extra.
            run["learning_overhead"] = (learner.seconds["update"] + learner.seconds["replay_target"]) / decode
            run["tokens_per_s_decode"] = sum(r["tokens"] for r in run["requests"]) / decode
            print(f"seed {seed} {policy:7s} decode {decode:.0f}s, collect {learner.seconds['collect']:.1f}s, "
                  f"update {learner.seconds['update']:.0f}s, replay target passes "
                  f"{learner.seconds['replay_target']:.0f}s", flush=True)
            results["runs"].append(run)
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
