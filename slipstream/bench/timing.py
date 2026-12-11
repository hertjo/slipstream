"""Timing that survives scrutiny: warm-up kept apart, device-synchronised clocks, intervals on every ratio."""
from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import asdict, dataclass

import numpy as np
import torch


def environment(device: torch.device) -> dict:
    """Everything a reader needs to know before trusting a number."""
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or device.type
    commit = os.environ.get("SLIPSTREAM_COMMIT")     # set by cloud/run.sh, where there is no .git
    if not commit:
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
        commit = (git.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")) or "unknown"
    return {"device": device.type, "gpu": gpu, "torch": torch.__version__, "commit": commit}


@dataclass
class Runs:
    """Per-request measurements of one configuration, timed runs only."""
    name: str
    tokens: list[int]            # tokens generated per request
    seconds: list[float]         # wall time per request
    passes: list[int]            # target passes per request
    warmup_seconds: list[float]  # discarded runs, reported so compile and cache effects stay visible

    @property
    def per_token_ms(self) -> np.ndarray:
        return 1000 * np.asarray(self.seconds) / np.asarray(self.tokens)

    @property
    def tokens_per_s(self) -> float:
        return sum(self.tokens) / sum(self.seconds)

    @property
    def tau(self) -> float:
        return sum(self.tokens) / sum(self.passes)

    def summary(self) -> dict:
        ms = self.per_token_ms
        return {"name": self.name, "requests": len(self.tokens), "tokens": sum(self.tokens),
                "tokens_per_s": self.tokens_per_s, "tau": self.tau,
                "ms_per_token_p50": float(np.percentile(ms, 50)), "ms_per_token_p95": float(np.percentile(ms, 95)),
                "warmup_runs": len(self.warmup_seconds), **{"raw": asdict(self)}}


def measure(name: str, run, requests: list, warmup: int = 3) -> Runs:
    """Time `run(request) -> decode.Result` on every request, after `warmup` untimed requests.

    The decode loop synchronises the device before reading the clock, so each wall time is the time the
    GPU actually took, not the time Python took to enqueue it.
    """
    warm = [run(requests[i % len(requests)]).seconds for i in range(warmup)]
    tokens, seconds, passes = [], [], []
    for req in requests:
        res = run(req)
        tokens.append(len(res.tokens))
        seconds.append(res.seconds)
        passes.append(len(res.accepted))
    return Runs(name, tokens, seconds, passes, warm)


def speedup(base: Runs, other: Runs, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Ratio of throughputs with a paired bootstrap 95% interval.

    Both configurations ran the same requests in the same order, so requests are resampled as pairs:
    the interval then reflects how the speedup varies across prompts, not the variance of either alone.
    """
    tb, sb = np.asarray(base.tokens), np.asarray(base.seconds)
    to, so = np.asarray(other.tokens), np.asarray(other.seconds)
    assert len(tb) == len(to), "speedup needs the same requests on both sides"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tb), size=(n_boot, len(tb)))
    ratios = (to[idx].sum(1) / so[idx].sum(1)) / (tb[idx].sum(1) / sb[idx].sum(1))
    point = (to.sum() / so.sum()) / (tb.sum() / sb.sum())
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"speedup": float(point), "ci95": [float(lo), float(hi)]}
