#!/usr/bin/env bash
# Fetch from the controller every half hour until its job has ended, or for at most HOURS hours.
#
#   PROJECT=my-project HOURS=6 cloud/watch.sh
#
# Ends early, with exit code 6, when the controller cannot be reached three times in a row (an expired
# login, for example); the controller itself is not affected by that.
set -uo pipefail
: "${PROJECT:?set PROJECT to the cloud project}"
here=$(dirname "$0")
deadline=$(( $(date +%s) + ${HOURS:-6} * 3600 ))
failures=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  sleep "${EVERY:-1800}"
  if "$here/controller.sh" fetch > /tmp/slip-watch-fetch.log 2>&1; then
    failures=0
    grep -q '^DRIVE_EXIT=' "$here/../runs/cloud-logs/controller-drive.log" && { echo "the controller's job has ended"; exit 0; }
  else
    failures=$((failures + 1))
    [ $failures -ge 3 ] && { echo "the controller cannot be reached"; tail -n 5 /tmp/slip-watch-fetch.log; exit 6; }
  fi
done
echo "still running after ${HOURS:-6} h"
