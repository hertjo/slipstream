#!/usr/bin/env bash
# Draw the paper's small figures with Splinx: paper/figures/render.sh [name ...]
# SPLINX=<path to the splinx repo> (default ../splinx next to this repo); PREVIEW=<dir> also writes PNGs.
set -euo pipefail
cd "$(dirname "$0")/../.."
SPLINX=${SPLINX:-$HOME/Desktop/personal-projects/splinx}
SPLINX_CLI=$SPLINX/target/release/splinx-cli PYTHONPATH=$SPLINX/clients/python \
  "$SPLINX/clients/python/.venv/bin/python" paper/figures/margin.py "$@"
