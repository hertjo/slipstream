#!/usr/bin/env bash
# Run a job with cloud/run.sh until it finishes, starting a new VM after every preemption.
#
#   TRIES=12 MAX_HOURS=6 cloud/retry.sh bash scripts/experiments.sh
#
# cloud/run.sh exits 3 when its VM vanished and 1 when no zone had a GPU; both are worth another try,
# since the job skips what it has finished. Any other exit code ends the loop: 0 is success, and a job
# that fails by itself would fail again, and 6 means the cloud API cannot be reached, which needs a person. The budget guard in cloud/run.sh still applies to every try.
set -uo pipefail
TRIES=${TRIES:-12}
PREFIX=${PREFIX:-slip}
ZONES=${ZONES:-"us-east4-c us-central1-a europe-west1-b us-east1-b us-central1-b us-central1-c us-east1-c us-east1-d us-east4-a us-west1-a us-west1-b us-west1-c us-west4-a us-west4-c europe-west4-a europe-west4-b europe-west4-c europe-west1-c"}
export ZONES
for try in $(seq 1 "$TRIES"); do
  echo "== try $try of $TRIES: $*   ($(date '+%m-%d %H:%M'))"
  NAME=$PREFIX-$(date +%m%d-%H%M) "$(dirname "$0")/run.sh" "$@"
  code=$?
  echo "== try $try ended with exit code $code   ($(date '+%m-%d %H:%M'))"
  case $code in
    0) exit 0 ;;
    1|3) sleep 120 ;;            # no capacity, or preempted: wait a little and go again
    *) exit $code ;;
  esac
done
echo "== gave up after $TRIES tries"
exit 5
