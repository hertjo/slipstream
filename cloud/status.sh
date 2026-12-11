#!/usr/bin/env bash
# What is running in the cloud project right now, and what the runs have cost so far.
#
#   cloud/status.sh
set -euo pipefail
PROJECT=${PROJECT:-pocketsplat}
echo "instances in $PROJECT:"
gcloud compute instances list --project "$PROJECT" \
  --format="table[no-heading](name,zone.basename(),machineType.basename(),status,creationTimestamp)" | sed 's/^/  /'
echo "ledger:"
python3 "$(dirname "$0")/ledger.py" total
