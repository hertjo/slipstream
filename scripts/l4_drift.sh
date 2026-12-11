#!/usr/bin/env bash
# The drift experiment on the development pair (Qwen3-0.6B target, a head trained on chat), on one L4.
#
#   MAX_HOURS=5 cloud/run.sh bash scripts/l4_drift.sh
#
# Two streams, three policies each (frozen, recent, replay):
#   sharper   chat, German answers, chat     (a frozen chat head keeps about half as much there)
#   planned   chat, code, medical, chat
# Results are written after every finished pass and a rerun skips what is there, so a preempted run
# continues with the pass it was in. N, MAX_NEW and SEEDS can be set from outside.
set -euo pipefail
HEAD=${HEAD:-runs/head-0.6b-chat-20k}
REPLAY=${REPLAY:-data/chat-0.6b-20k.jsonl}
OUT=docs/results/dev
[ -f "$HEAD/head.safetensors" ] || { echo "no head at $HEAD"; exit 1; }
[ -f "$REPLAY" ] || { echo "no replay data at $REPLAY"; exit 1; }
mkdir -p $OUT

COMMON="--target Qwen/Qwen3-0.6B --head $HEAD --replay $REPLAY --n ${N:-60} --probe 12
        --max-new ${MAX_NEW:-128} --seeds ${SEEDS:-0}"
python -m slipstream.bench.drift $COMMON --phases chat german chat --out $OUT/e4-german.json
python -m slipstream.bench.drift $COMMON --phases chat code medical chat --out $OUT/e4-planned.json
echo "== drift done"
