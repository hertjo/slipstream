#!/usr/bin/env bash
# Run a job with cloud/run.sh until it finishes, starting a new VM after every preemption.
#
#   MAX_HOURS=12 cloud/retry.sh bash scripts/experiments.sh
#
# What happens after a try depends on how cloud/run.sh ended:
#   0      the job finished: done.
#   2, 3   no zone had a GPU, or the VM was preempted. The job skips what it has finished, so this is
#          always worth another try: after two minutes for a preemption, after a wait that grows to
#          fifteen minutes while there is no capacity. Up to GIVE_UP_HOURS (default 72) in total.
#   else   the job itself failed, or the guard refused (budget, another instance), or the cloud API cannot
#          be reached. FAILURES tries (default 3) in a row, since a failure can be a download hiccup; then
#          the loop ends with that code, because a job that fails by itself would fail again.
# The budget guard in cloud/run.sh applies to every try.
set -uo pipefail
PREFIX=${PREFIX:-slip}
FAILURES=${FAILURES:-3}
ZONES=${ZONES:-"us-east4-c us-central1-a europe-west1-b us-east1-b us-central1-b us-central1-c us-east1-c us-east1-d us-east4-a us-west1-a us-west1-b us-west1-c us-west4-a us-west4-c europe-west4-a europe-west4-b europe-west4-c europe-west1-c"}
export ZONES
deadline=$(( $(date +%s) + ${GIVE_UP_HOURS:-72} * 3600 ))
try=0 failed=0 wait=120
while [ "$(date +%s)" -lt "$deadline" ]; do
  try=$((try + 1))
  echo "== try $try: $*   ($(date '+%m-%d %H:%M'))"
  NAME=$PREFIX-$(date +%m%d-%H%M) "$(dirname "$0")/run.sh" "$@"
  code=$?
  echo "== try $try ended with exit code $code   ($(date '+%m-%d %H:%M'))"
  case $code in
    0) echo "== FINISHED"; exit 0 ;;
    3) failed=0 wait=120; sleep 120 ;;                         # preempted: go again soon
    2) failed=0; sleep $wait; wait=$(( wait < 900 ? wait * 2 : 900 )) ;;   # no capacity anywhere: back off
    *) failed=$((failed + 1))
       [ $failed -ge "$FAILURES" ] && { echo "== GAVE UP: $failed tries in a row ended with exit code $code"; exit $code; }
       sleep 120 ;;
  esac
done
echo "== GAVE UP: not finished after ${GIVE_UP_HOURS:-72} hours of tries"
exit 5
