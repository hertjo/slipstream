#!/usr/bin/env bash
# The whole 8B sequence in its fixed order: the offline experiments, then the drift experiment.
#
#   cloud/controller.sh start bash scripts/sequence_8b.sh
set -euo pipefail
bash scripts/experiments.sh
bash scripts/drift_8b.sh
echo "== sequence done"
