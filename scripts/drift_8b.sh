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
#
# An update has to fit on the card next to the target. Before anything is served, the longest training
# window that does is measured (512, then 384, then 256 tokens) and the rule below picks it: no update out
# of memory, and at least 1 GB left at the peak. Every run after that fails, instead of skipping, if an
# update does not fit.
set -euo pipefail
TARGET=${TARGET:-Qwen/Qwen3-8B}
TAG=${TAG:-8b}
OUT=docs/results/$TAG
mkdir -p $OUT
# Lets the allocator grow and shrink its blocks, so memory freed by decoding can be reused by an update.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

TRAIN_LEN=""
for length in ${WINDOWS:-512 384 256}; do
  report=$OUT/online-memory-$length.json
  [ -f $report ] || python -m slipstream.bench.memory --target $TARGET --online --lengths $length \
    --steps ${DEPTH:-5} --out $report
  if python - $report <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
o = r["online"]
fits = o["updates_out_of_memory"] == 0 and max(o["decode_peak_gb"], o["update_peak_gb"]) <= r["gpu_gb"] - 1.0
sys.exit(0 if fits else 1)
PY
  then TRAIN_LEN=$length; break; fi
done
[ -n "$TRAIN_LEN" ] || { echo "no training window fits next to $TARGET on this card"; exit 1; }
echo "== training window: $TRAIN_LEN tokens"

COMMON="--target $TARGET --head runs/head-$TAG-main --replay data/chat-$TAG.jsonl --probe 12
        --max-new 128 --steps ${DEPTH:-5} --train-len $TRAIN_LEN --fail-on-skipped"

# A few real requests first: minutes, not hours, to find out whether the whole loop works on this card.
[ -f $OUT/e4-smoke.json ] || python -m slipstream.bench.drift $COMMON --phases chat german --lengths 8 8 \
  --policies recent replay --seeds 0 --out $OUT/e4-smoke.json

python -m slipstream.bench.drift $COMMON --phases chat german chat --lengths ${HEADLINE:-100 400 100} \
  --seeds ${SEEDS:-0 1} --out $OUT/e4-german.json
python -m slipstream.bench.drift $COMMON --phases chat code medical chat --n ${N:-150} \
  --seeds 0 --out $OUT/e4-planned.json
echo "== drift done"
