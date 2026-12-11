#!/usr/bin/env bash
# The whole test suite on the GPU, with the slow sampling test switched on.
#
#   cloud/run.sh bash scripts/gpu_tests.sh
set -uo pipefail
mkdir -p docs/results/dev
SLIPSTREAM_SAMPLES=1500 python -m pytest -q -rA 2>&1 | tail -n 80 > docs/results/dev/pytest-gpu.txt
code=${PIPESTATUS[0]}
tail -n 3 docs/results/dev/pytest-gpu.txt
exit $code
