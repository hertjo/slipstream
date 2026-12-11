#!/usr/bin/env bash
# How much memory and time one training update takes with the 8B target, for each kind of head we train.
#
#   MAX_HOURS=1 cloud/run.sh bash scripts/timing_8b.sh
set -euo pipefail
OUT=docs/results/preflight
python -m slipstream.bench.memory --target Qwen/Qwen3-8B --steps 5 --loss kl --out $OUT/memory-8b-fixed-depth5-kl.json
python -m slipstream.bench.memory --target Qwen/Qwen3-8B --steps 5 --loss tv --out $OUT/memory-8b-fixed-depth5-tv.json
python -m slipstream.bench.memory --target Qwen/Qwen3-8B --steps 1 --loss kl --out $OUT/memory-8b-fixed-depth1-kl.json
