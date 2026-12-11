#!/usr/bin/env bash
# One long shifted phase on the development pair: does a learning head keep improving with more traffic?
#
#   MAX_HOURS=6 cloud/retry.sh bash scripts/l4_drift_long.sh
#
# In the short streams (60 requests per phase) learning moved the kept tokens per pass by a few percent on
# the new traffic and cost a few percent on chat. Offline, the same head needed 20,000 sequences to get
# where it is, so 60 requests may simply be too few; and the learning rate was never looked at. Here the
# German phase is 600 requests long, once with the default learning rate (5e-5) and once with a fifth of
# it. Both are reported. Resumable per policy.
set -euo pipefail
COMMON="--target Qwen/Qwen3-0.6B --head runs/head-0.6b-chat-20k --replay data/chat-0.6b-20k.jsonl
        --phases chat german chat --lengths 40 600 40 --probe 12 --max-new 128 --seeds 0"
python -m slipstream.bench.drift $COMMON --out docs/results/dev/e4-german-long.json
python -m slipstream.bench.drift $COMMON --lr 1e-5 --policies recent replay --out docs/results/dev/e4-german-long-lr1e-5.json
echo "== long drift done"
