import os

import pytest
import torch

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

SMALL = os.environ.get("SLIPSTREAM_TEST_MODEL", "Qwen/Qwen3-0.6B")


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@pytest.fixture(scope="session")
def dev():
    return device()


@pytest.fixture(scope="session")
def small_fp32(dev):
    """The test model in fp32, so a comparison with the reference measures the code, not the rounding."""
    from slipstream.model import Qwen3
    return Qwen3.load(SMALL, dtype=torch.float32, device=dev)


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(SMALL, token=False)


PROMPTS = [
    "Explain why the sky is blue in two sentences.",
    "def fibonacci(n):",
    "A 54-year-old man presents with crushing chest pain radiating to the left arm. The most likely diagnosis is",
    "List three prime numbers greater than 100.",
]
