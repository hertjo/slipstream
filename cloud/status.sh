#!/usr/bin/env bash
# What is running in the cloud project right now, and what the runs have cost so far.
#
#   PROJECT=my-project cloud/status.sh
set -euo pipefail
PROJECT=${PROJECT:?set PROJECT to your Google Cloud project id}
echo "instances in $PROJECT:"
gcloud compute instances list --project "$PROJECT" \
  --format="table[no-heading](name,zone.basename(),machineType.basename(),status,creationTimestamp)" | sed 's/^/  /'
echo "ledger:"
python3 "$(dirname "$0")/ledger.py" total
