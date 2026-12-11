#!/usr/bin/env bash
# The drift experiment with the 8B target: a head trained on chat serves traffic that changes.
#
#   MAX_HOURS=12 cloud/retry.sh bash scripts/drift_8b.sh
#
# Policies everywhere: frozen, recent, replay with a rate of 0.3. Tree drafting, greedy.
#   headline   chat (100 requests), German answers (400), chat (100); 2 seeds
#   second     chat, code, medical, chat (150 each); 1 seed
# The German phase is 400 requests because on the development pair a learning head needed 200 to 300
# to reach its plateau. Each pass is written when it finishes and skipped on a rerun.
set -euo pipefail
TARGET=${TARGET:-Qwen/Qwen3-8B}
TAG=${TAG:-8b}
OUT=docs/results/$TAG
COMMON="--target $TARGET --head runs/head-$TAG-main --replay data/chat-$TAG.jsonl --probe 12
        --max-new 128 --steps ${DEPTH:-5} --train-len 512"
mkdir -p $OUT

# A few requests first, to find out in minutes whether an update fits on the card next to this target.
[ -f $OUT/e4-smoke.json ] || python -m slipstream.bench.drift $COMMON --phases chat german --lengths 8 8 \
  --policies recent replay --seeds 0 --fail-on-skipped --out $OUT/e4-smoke.json

python -m slipstream.bench.drift $COMMON --phases chat german chat --lengths ${HEADLINE:-100 400 100} \
  --seeds ${SEEDS:-0 1} --out $OUT/e4-german.json
python -m slipstream.bench.drift $COMMON --phases chat code medical chat --n ${N:-150} \
  --seeds 0 --out $OUT/e4-planned.json
echo "== drift done"
