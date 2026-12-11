#!/usr/bin/env bash
# The development job: the test suite on the GPU, and only if it passes, the drift experiment on the
# development pair.
#
#   MAX_HOURS=6 cloud/run.sh bash scripts/dev_job.sh
set -euo pipefail
[ -f docs/results/dev/pytest-gpu.ok ] || { bash scripts/gpu_tests.sh && touch docs/results/dev/pytest-gpu.ok; }
bash scripts/l4_drift.sh
