"""Which device to run on."""
import os

import torch


def pick_device() -> str:
    """SLIPSTREAM_DEVICE if set (e.g. cpu, to leave the GPU to a timed run), else cuda, mps, cpu in that order."""
    if os.environ.get("SLIPSTREAM_DEVICE"):
        return os.environ["SLIPSTREAM_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
