#!/usr/bin/env bash
# Run one command on a spot GPU in Google Cloud, copy results back, and always delete the VM.
#
#   cloud/run.sh bash scripts/l4_dev.sh                    # a whole experiment script
#   MACHINE=a2-ultragpu-1g GPU=nvidia-a100-80gb cloud/run.sh ...   # another GPU
#
# Settings (env vars): PROJECT (default pocketsplat), ZONES, MACHINE, NAME, DISK_GB, KEEP=1 to keep the VM,
# MAX_HOURS (default 6): the VM deletes itself after that long, whatever happens here,
# BUDGET_USD (default 400): no VM is created if its full lifetime could take the total past it (cloud/ledger.py).
set -euo pipefail

PROJECT=${PROJECT:-pocketsplat}
ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c us-east4-c us-west1-a"}   # spot capacity moves around
MACHINE=${MACHINE:-g2-standard-8}            # 8 vCPU, 32 GB RAM, 1x L4 (24 GB)
NAME=${NAME:-slip-$(date +%m%d-%H%M)}
DISK_GB=${DISK_GB:-150}                      # models, data, checkpoints
MAX_HOURS=${MAX_HOURS:-6}
IMAGE_FAMILY=common-cu129-ubuntu-2204-nvidia-580   # Deep Learning VM: NVIDIA driver already installed
CMD="$*"
[ -z "$CMD" ] && { echo "usage: cloud/run.sh <command>"; exit 1; }

ROOT=$(cd "$(dirname "$0")/.." && pwd)
ZONE=""
LEDGER="python3 $ROOT/cloud/ledger.py"

# Two guards before anything is created. The project may run one GPU at a time, so a VM that is still
# there is either another run or a leak; and the budget must cover this VM's whole lifetime.
existing=$(gcloud compute instances list --project "$PROJECT" --format="value(name,zone.basename(),status)")
[ -n "$existing" ] && { echo "refusing: an instance already exists in $PROJECT:"; echo "$existing"; exit 1; }
$LEDGER check "$MACHINE" "$MAX_HOURS"

cleanup() {
  # Runs on every exit (success, error, Ctrl-C): a forgotten GPU VM is the expensive failure mode.
  if [ -n "$ZONE" ] && [ "${KEEP:-0}" != 1 ]; then
    echo "== deleting $NAME"
    for try in 1 2 3; do                                     # retry: one API timeout must not leave a GPU running
      gcloud compute instances delete "$NAME" --zone "$ZONE" --project "$PROJECT" --quiet && break
      sleep 20
    done
    # Close the ledger entry only once the VM is really gone; otherwise it is charged to its deadline.
    gcloud compute instances describe "$NAME" --zone "$ZONE" --project "$PROJECT" >/dev/null 2>&1 || $LEDGER end "$NAME"
  fi
}
trap cleanup EXIT

# 1. Create the VM: try zones until one has spot L4 capacity.
for z in $ZONES; do
  echo "== trying $z"
  if gcloud compute instances create "$NAME" --project "$PROJECT" --zone "$z" \
      --machine-type "$MACHINE" --accelerator type=${GPU:-nvidia-l4},count=1 \
      --provisioning-model SPOT --instance-termination-action DELETE --max-run-duration "${MAX_HOURS}h" \
      --maintenance-policy TERMINATE --boot-disk-size "${DISK_GB}GB" \
      --image-family "$IMAGE_FAMILY" --image-project deeplearning-platform-release \
      --metadata install-nvidia-driver=True --quiet; then
    ZONE=$z; $LEDGER start "$NAME" "$MACHINE" "$ZONE" "$MAX_HOURS"; break
  fi
done
[ -z "$ZONE" ] && { echo "no spot ${GPU:-nvidia-l4} available in: $ZONES"; exit 1; }

ssh() { gcloud compute ssh "$NAME" --zone "$ZONE" --project "$PROJECT" --quiet --command "$1"; }

# 2. Wait for SSH and the GPU driver.
for i in $(seq 1 30); do ssh "nvidia-smi -L" 2>/dev/null && break; sleep 10; done

# 3. Ship the code (tracked files only, so no data/, runs/ or .venv/), install, run.
echo "== uploading code"
# Finished runs go up too, so a rerun after a preemption skips them.
(cd "$ROOT" && { git ls-files; [ -d runs ] && find runs -type f -not -path '*/model/*' -not -name '*.log'; } \
  | tr '\n' '\0' | xargs -0 tar czf /tmp/$NAME.tgz)
gcloud compute scp /tmp/$NAME.tgz "$NAME":~/code.tgz --zone "$ZONE" --project "$PROJECT" --quiet
ssh "mkdir -p slipstream && tar xzf code.tgz -C slipstream && curl -LsSf https://astral.sh/uv/install.sh | sh"
echo "== running: $CMD"
# nohup + log file: a dropped SSH connection doesn't kill the run; we poll the log until it finishes.
# The job goes up as a script file, so there's no escaping inside escaping on the command line.
JOB_FILE=/tmp/$NAME-job.sh
cat > "$JOB_FILE" <<JOB
#!/bin/bash
cd ~/slipstream
export PATH=\$HOME/.local/bin:\$PATH HF_HUB_DISABLE_IMPLICIT_TOKEN=1
uv sync -q && uv run $CMD
echo EXIT=\$? >> ~/slipstream/run.log
JOB
gcloud compute scp "$JOB_FILE" "$NAME":~/slipstream/job.sh --zone "$ZONE" --project "$PROJECT" --quiet
# Fully detached from this SSH session (tmux, else setsid). A plain "nohup ... &" kept the session
# open, so this call used to block until the whole job had ended.
ssh "cd slipstream && : > run.log && (tmux new-session -d -s job 'bash job.sh >> run.log 2>&1' 2>/dev/null || setsid nohup bash job.sh >> run.log 2>&1 < /dev/null &)" < /dev/null || true

pull() {
  # Bring the results home (adapters, logs, metrics; never the multi-GB full fine-tune weights).
  # Runs (head weights, logs), generated data and result json; the data is small enough to keep.
  ssh "cd slipstream && mkdir -p runs data docs/results && tar czf ~/runs.tgz runs data docs/results run.log" || return 0
  gcloud compute scp "$NAME":~/runs.tgz /tmp/$NAME-runs.tgz --zone "$ZONE" --project "$PROJECT" --quiet || return 0
  mkdir -p "$ROOT/runs/cloud-logs"
  tar xzf /tmp/$NAME-runs.tgz -C "$ROOT" && mv "$ROOT/run.log" "$ROOT/runs/cloud-logs/$NAME.log"
}

i=0
while true; do
  sleep 60
  i=$((i + 1))
  status=$(gcloud compute instances describe "$NAME" --zone "$ZONE" --project "$PROJECT" --format='value(status)' 2>/dev/null || echo GONE)
  [ "$status" = RUNNING ] || { echo "VM is $status (preempted?); rerun the same command to resume"; exit 1; }
  ssh "tail -n 2 slipstream/run.log" || true                # a flaky SSH round is not a reason to stop
  ssh "grep -q '^EXIT=' slipstream/run.log" 2>/dev/null && break || true
  [ $((i % 10)) = 0 ] && pull                               # every 10 min: a preemption loses at most one run
done

echo "== downloading runs/"
pull
grep '^EXIT=' "$ROOT/runs/cloud-logs/$NAME.log"
