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
# An update has to fit on the card next to the target. Before the real passes, settings are tried from the
# largest down: the training window in tokens and the rows per unroll step in an update's loss. For each, a
# synthetic worst case is measured (every request longer than the window, half the samples replayed), and
# then eighteen real requests are served with updates. The first setting under which no update runs out of
# memory and the peak stays 1 GB under the card is used for everything after. Runs after that stop, instead
# of skipping, if an update does not fit.
set -euo pipefail
TARGET=${TARGET:-Qwen/Qwen3-8B}
TAG=${TAG:-8b}
OUT=docs/results/$TAG
mkdir -p $OUT
# Lets the allocator grow and shrink its blocks, so memory freed by decoding can be reused by an update.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
BASE="--target $TARGET --head runs/head-$TAG-main --replay data/chat-$TAG.jsonl --probe 12
      --max-new 128 --steps ${DEPTH:-5} --fail-on-skipped"

fits() {                                     # fits <file> <key holding the run's numbers, or "runs">
  python - "$1" "$2" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
if sys.argv[2] == "online":
    card, o = r["gpu_gb"], r["online"]
    ok = o["updates_out_of_memory"] == 0 and max(o["decode_peak_gb"], o["update_peak_gb"]) <= card - 1.0
else:
    card = r["card_gb"]
    # Both policies must have finished: a pass that failed is not in the file.
    ok = len(r["runs"]) == 2 and all(x["updates_skipped_out_of_memory"] == 0 and x["peak_update_gb"] <= card - 1.0
                                     for x in r["runs"])
sys.exit(0 if ok else 1)
PY
}

SETTING=""
for setting in ${SETTINGS:-512:128 512:64 384:64 256:64 256:32}; do
  length=${setting%:*}; rows=${setting#*:}
  check=$OUT/online-memory-$length-$rows.json
  smoke=$OUT/e4-smoke-$length-$rows.json
  [ -f $check ] || python -m slipstream.bench.memory --target $TARGET --online --lengths $length \
    --positions $rows --steps ${DEPTH:-5} --out $check
  fits $check online || { echo "== $setting: the synthetic worst case does not fit"; continue; }
  # The smoke run is allowed to fail: a failure is the answer for this setting, and the next one is tried.
  [ -f $smoke ] || python -m slipstream.bench.drift $BASE --train-len $length --positions $rows \
    --phases chat medical german --lengths 6 6 6 --policies recent replay --seeds 0 --out $smoke \
    || echo "== $setting: the real requests did not fit"
  if [ -f $smoke ] && fits $smoke runs; then SETTING=$setting; break; fi
done
[ -n "$SETTING" ] || { echo "no setting fits next to $TARGET on this card"; exit 1; }
echo "== updates: a window of ${SETTING%:*} tokens, ${SETTING#*:} rows per unroll step"
COMMON="$BASE --train-len ${SETTING%:*} --positions ${SETTING#*:}"

python -m slipstream.bench.drift $COMMON --phases chat german chat --lengths ${HEADLINE:-100 400 100} \
  --seeds ${SEEDS:-0 1} --out $OUT/e4-german.json
python -m slipstream.bench.drift $COMMON --phases chat code medical chat --n ${N:-150} \
  --seeds 0 --out $OUT/e4-planned.json
echo "== drift done"
