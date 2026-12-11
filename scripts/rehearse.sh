#!/usr/bin/env bash
# Rehearse the experiment script end to end at toy size, with a preemption in the middle.
#
#   PROJECT=my-project scripts/rehearse.sh
#
# Runs scripts/experiments.sh with Qwen3-0.6B standing in for the target, deletes the VM after KILL_AFTER
# minutes as a preemption would, checks that the runner reports the run as incomplete, then runs the same
# command again and checks that it finishes and that training resumed instead of starting over.
set -uo pipefail
cd "$(dirname "$0")/.."
KILL_AFTER=${KILL_AFTER:-14}
export TARGET=Qwen/Qwen3-0.6B DRAFT=Qwen/Qwen3-0.6B-Base TAG=rehearsal N_TRAIN=3000 N_EVAL=3 MAX_NEW=48
export CHECKPOINT_MINUTES=1 MAX_HOURS=2 PROJECT=${PROJECT:?set PROJECT to your Google Cloud project id}
# The job file is written on this machine, so the settings travel inside the command line.
JOB="env TARGET=$TARGET DRAFT=$DRAFT TAG=$TAG N_TRAIN=$N_TRAIN N_EVAL=$N_EVAL MAX_NEW=$MAX_NEW CHECKPOINT_MINUTES=$CHECKPOINT_MINUTES bash scripts/experiments.sh"

NAME=slip-rehearsal-a cloud/run.sh $JOB > /tmp/slip-rehearsal-a.log 2>&1 &
runner=$!
sleep $((KILL_AFTER * 60))
zone=$(gcloud compute instances list --project $PROJECT --filter="name=slip-rehearsal-a" --format="value(zone.basename())")
echo "== simulating a preemption: deleting slip-rehearsal-a in $zone"
gcloud compute instances delete slip-rehearsal-a --zone "$zone" --project $PROJECT --quiet
wait $runner
first=$?
echo "== first run exited with $first (3 means: reported as incomplete)"

NAME=slip-rehearsal-b cloud/run.sh $JOB > /tmp/slip-rehearsal-b.log 2>&1
second=$?
echo "== second run exited with $second"
grep -h "resuming at update\|already measured\|nothing left" runs/cloud-logs/slip-rehearsal-b.log || echo "(no resume lines in the second log)"
python3 cloud/ledger.py total
[ $first = 3 ] && [ $second = 0 ] && [ -f docs/results/rehearsal/e1.json ] && [ -f docs/results/rehearsal/e2.json ] \
  && echo "== REHEARSAL PASSED" || { echo "== REHEARSAL FAILED"; exit 1; }
