#!/usr/bin/env bash
# The development pipeline on one L4: data from the target, a head trained on it, and a benchmark.
#
#   cloud/run.sh bash scripts/l4_dev.sh
#
# Target Qwen3-0.6B. About 1.5 h on a spot L4. Each step skips work already done, so a rerun after a
# preemption picks up where it stopped.
set -euo pipefail
TARGET=Qwen/Qwen3-0.6B
DATA=data/chat-0.6b-20k.jsonl
HEAD=runs/head-0.6b-chat-20k

# 1. Responses from the target, with vLLM in its own environment (it pins its own torch).
if [ ! -f "${DATA%.jsonl}.meta.json" ]; then
  uv venv -q .venv-gen && uv pip install -q --python .venv-gen vllm datasets
  VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONPATH=. .venv-gen/bin/python -m slipstream.train.data --target $TARGET --domain chat --n 20000 \
    --max-new 256 --engine vllm --out $DATA
fi

# 2. The head.
if [ ! -f $HEAD/head.safetensors ]; then
  python -m slipstream.train.offline --target $TARGET --data $DATA --out $HEAD --epochs 1 --accumulate 16
fi

# 3. Plain decoding, the draft model and the head, on held-out prompts of every domain.
python -m slipstream.bench.run --target $TARGET --head $HEAD --draft-model Qwen/Qwen3-0.6B-Base \
  --domains chat code math medical --n 20 --max-new 192 --temperature 0 1 \
  --out docs/results/l4-0.6b.json
