"""Prompts per domain, and responses written by the target itself.

The head has to predict the target, not the people who wrote a dataset, so every training response is the
target's own continuation. Held-out prompts come from splits that training never reads.

    python -m slipstream.train.data --target Qwen/Qwen3-0.6B --domain chat --n 600 --out data/chat-0.6b.jsonl
    python -m slipstream.train.data ... --engine vllm      # on a GPU, much faster
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from ..device import pick_device

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


SHIFTED = {
    "german": "\n\nBitte antworte ausschließlich auf Deutsch.",
    "json": '\n\nAnswer only with a JSON object with the keys "summary" (a string) and "points" (a list of strings).',
}


def prompts(domain: str, split: str, n: int, seed: int = 0) -> list[str]:
    """n user prompts for a domain. split is "train" or "test"; the two never overlap."""
    from datasets import load_dataset
    if domain == "chat":
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft" if split == "train" else "test_sft")
        rows = (r["messages"][0]["content"] for r in ds.shuffle(seed=seed))
    elif domain == "code":
        if split == "train":
            ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train").shuffle(seed=seed)
            rows = (r["problem"] for r in ds)
        else:
            ds = load_dataset("openai/openai_humaneval", split="test")
            rows = ("Complete this Python function.\n\n" + r["prompt"] for r in ds)
    elif domain == "math":
        ds = load_dataset("openai/gsm8k", "main", split=split).shuffle(seed=seed)
        rows = (r["question"] for r in ds)
    elif domain == "medical":
        ds = load_dataset("GBaker/MedQA-USMLE-4-options", split=split).shuffle(seed=seed)
        rows = (r["question"] + "\n" + "\n".join(f"{k}. {v}" for k, v in sorted(r["options"].items()))
                + "\nExplain your reasoning, then give the answer." for r in ds)
    elif domain in SHIFTED:
        # Chat questions asked so that the answer leaves the training distribution: another language, or a
        # strict output format. Read from the end of the shuffle, so they are never the "chat" prompts.
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft" if split == "train" else "test_sft")
        ds = ds.shuffle(seed=seed)
        rows = (ds[i]["messages"][0]["content"] + SHIFTED[domain] for i in reversed(range(len(ds))))
    elif domain == "mtbench":
        ds = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
        rows = (r["prompt"][0] for r in ds)
    else:
        raise ValueError(domain)
    out = []
    for text in rows:
        if 20 <= len(text) <= 2000:            # drop empty and very long prompts
            out.append(text)
        if len(out) == n:
            break
    return out


def chat_ids(tokenizer, prompt: str) -> list[int]:
    """The prompt in the target's chat template, non-thinking mode."""
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    return tokenizer(text).input_ids


@torch.no_grad()
def respond(target_id: str, texts: list[str], out: Path, max_new: int, temperature: float, batch: int,
            device: str) -> None:
    """Append {"prompt", "response"} token ids to `out`, skipping prompts already there (resumable)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(target_id, token=False, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(target_id, dtype=torch.bfloat16, token=False).to(device).eval()
    done = sum(1 for _ in out.open()) if out.exists() else 0
    eos = set(model.generation_config.eos_token_id)
    t0, made = time.time(), 0
    with out.open("a") as f:
        for i in range(done, len(texts), batch):
            ids = [chat_ids(tok, t) for t in texts[i:i + batch]]
            enc = tok.pad({"input_ids": ids}, return_tensors="pt").to(device)
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=temperature > 0,
                                 temperature=temperature or None, top_p=None, top_k=None)
            for p, row in zip(ids, gen[:, enc.input_ids.shape[1]:].tolist()):
                end = next((j + 1 for j, t in enumerate(row) if t in eos), len(row))
                f.write(json.dumps({"prompt": p, "response": row[:end]}) + "\n")
                made += end
            f.flush()
            print(f"{min(i + batch, len(texts))}/{len(texts)} prompts, {made / (time.time() - t0):.0f} tok/s",
                  flush=True)
    meta = out.with_suffix(".meta.json")
    meta.write_text(json.dumps({"target": target_id, "max_new": max_new, "temperature": temperature,
                                "prompts": len(texts)}, indent=1))


def respond_vllm(target_id: str, texts: list[str], out: Path, max_new: int, temperature: float,
                 chunk: int = 2000) -> None:
    """Like `respond`, with vLLM's batched engine: about 20x faster on a GPU. Used for data only, never
    for decoding experiments. Written in chunks so a preempted run resumes where it stopped."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    # max_model_len: Qwen3 advertises 40k tokens of context, and reserving KV cache for that leaves an
    # 8B model no room on a 24 GB card. Prompts and replies here stay far below 4096.
    llm = LLM(target_id, dtype="bfloat16", gpu_memory_utilization=0.92, max_model_len=4096, seed=0)
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=temperature, max_tokens=max_new, seed=0)
    done = sum(1 for _ in out.open()) if out.exists() else 0
    t0, made = time.time(), 0
    with out.open("a") as f:
        for i in range(done, len(texts), chunk):
            ids = [chat_ids(tok, t) for t in texts[i:i + chunk]]
            outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in ids], params, use_tqdm=False)
            for p, o in zip(ids, outs):
                response = list(o.outputs[0].token_ids)
                f.write(json.dumps({"prompt": p, "response": response}) + "\n")
                made += len(response)
            f.flush()
            print(f"{min(i + chunk, len(texts))}/{len(texts)} prompts, {made / (time.time() - t0):.0f} tok/s",
                  flush=True)
    out.with_suffix(".meta.json").write_text(json.dumps(
        {"target": target_id, "max_new": max_new, "temperature": temperature, "prompts": len(texts),
         "engine": "vllm", "tokens_this_call": made, "seconds_this_call": round(time.time() - t0, 1)}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--domain", default="chat")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--engine", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    texts = prompts(a.domain, a.split, a.n)
    if a.engine == "vllm":
        # vLLM starts its engine in a child process; CUDA must not be initialised here before that, and the
        # child is spawned rather than forked (a forked child cannot use CUDA its parent already opened).
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        respond_vllm(a.target, texts, a.out, a.max_new, a.temperature)
    else:
        dev = pick_device()
        respond(a.target, texts, a.out, a.max_new, a.temperature, a.batch, dev)


if __name__ == "__main__":
    main()
