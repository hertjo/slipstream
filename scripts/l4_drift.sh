#!/usr/bin/env bash
# The drift experiment on the development pair (Qwen3-0.6B target, a head trained on chat), on one L4.
#
#   mkdir -p runs/replay && cp data/chat-0.6b-20k.jsonl runs/replay/     # once: the runner ships runs/, not data/
#   cloud/run.sh bash scripts/l4_drift.sh
#
# Two streams, three policies each (frozen, recent, replay):
#   planned   chat, code, medical, chat
#   sharper   chat, German answers, chat     (a frozen chat head keeps about half as much there)
# About 2 h on an L4 with the defaults. Results are written under runs/drift/ after every finished pass and
# a rerun skips what is there, so a preempted run continues with the pass it was in. N, MAX_NEW and SEEDS
# can be set from outside; a second seed about doubles the time.
set -euo pipefail
HEAD=${HEAD:-runs/head-0.6b-chat-20k}
REPLAY=${REPLAY:-runs/replay/chat-0.6b-20k.jsonl}
[ -f "$REPLAY" ] || REPLAY=data/chat-0.6b-20k.jsonl
[ -f "$HEAD/head.safetensors" ] || { echo "no head at $HEAD"; exit 1; }
[ -f "$REPLAY" ] || { echo "no replay data: copy data/chat-0.6b-20k.jsonl to runs/replay/ before launching"; exit 1; }

COMMON="--target Qwen/Qwen3-0.6B --head $HEAD --replay $REPLAY --n ${N:-60} --probe 12
        --max-new ${MAX_NEW:-128} --seeds ${SEEDS:-0}"
mkdir -p runs/drift docs/results

python -m slipstream.bench.drift $COMMON --phases chat code medical chat --out runs/drift/e4-dev.json
python -m slipstream.bench.drift $COMMON --phases chat german chat --out runs/drift/e4-dev-german.json
cp runs/drift/e4-dev.json runs/drift/e4-dev-german.json docs/results/
