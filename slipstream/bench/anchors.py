"""Plain decoding speed of one engine, to see how our baseline compares with engines people know.

    python -m slipstream.bench.anchors --model Qwen/Qwen3-0.6B --engine ours --out docs/results/anchors.json

Engines: ours, transformers (generate, greedy, KV cache), vllm (one request at a time). vLLM lives in its
own environment, so each engine is one call of this script; all of them append to the same json.

The rate is measured by differencing: every prompt is generated once with a short and once with a long
token budget, and the rate is the extra tokens over the extra time. Reading the prompt and any fixed cost
per request cancel, which a single timing would charge differently to each engine.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

SHORT, LONG = 16, 144


def timed(run, n_tokens: int, sync) -> float:
    sync()
    t0 = time.perf_counter()
    run(n_tokens)
    sync()
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True, choices=["ours", "transformers", "vllm"])
    ap.add_argument("--n", type=int, default=8, help="prompts")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from slipstream.train.data import chat_ids, prompts
    texts = prompts("chat", "test", a.n)
    peak_gb = None

    if a.engine == "vllm":
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        llm = LLM(a.model, dtype="bfloat16", gpu_memory_utilization=0.92, max_model_len=4096, seed=0)
        tok = llm.get_tokenizer()
        requests = [chat_ids(tok, t) for t in texts]

        def sync():                                      # generate returns when the tokens exist
            pass

        def runner(ids):
            def run(n):
                params = SamplingParams(temperature=0, max_tokens=n, min_tokens=n, ignore_eos=True)
                llm.generate([TokensPrompt(prompt_token_ids=ids)], params, use_tqdm=False)
            return run
    else:
        import torch
        from transformers import AutoTokenizer

        from slipstream.device import pick_device
        dev = torch.device(pick_device())
        tok = AutoTokenizer.from_pretrained(a.model, token=False)
        requests = [chat_ids(tok, t) for t in texts]

        def sync():
            if dev.type == "cuda":
                torch.cuda.synchronize()

        if a.engine == "ours":
            from slipstream.decode import generate
            from slipstream.model import Qwen3
            model = Qwen3.load(a.model, dtype=torch.bfloat16, device=dev)

            def runner(ids):
                prompt = torch.tensor(ids, device=dev)
                return lambda n: generate(model, prompt, n)          # no stop tokens: exactly n are made
        else:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, token=False).to(dev).eval()

            def runner(ids):
                prompt = torch.tensor([ids], device=dev)
                return lambda n: model.generate(prompt, max_new_tokens=n, min_new_tokens=n, do_sample=False,
                                                top_p=None, top_k=None, temperature=None, use_cache=True)

    for ids in requests[:2]:                             # warm-up: kernels, allocators, compilation
        runner(ids)(LONG)
    rates = []
    for ids in requests:
        run = runner(ids)
        short, long = timed(run, SHORT, sync), timed(run, LONG, sync)
        rates.append((LONG - SHORT) / (long - short))
    if a.engine != "vllm" and dev.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated() / 2**30

    rates.sort()
    row = {"model": a.model, "engine": a.engine, "prompts": len(rates), "tokens_per_s_median": rates[len(rates) // 2],
           "tokens_per_s_min": rates[0], "tokens_per_s_max": rates[-1], "peak_gb": peak_gb,
           "short": SHORT, "long": LONG}
    print(json.dumps(row), flush=True)
    rows = json.loads(a.out.read_text()) if a.out.exists() else []
    rows = [r for r in rows if (r["model"], r["engine"]) != (a.model, a.engine)] + [row]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
