#!/usr/bin/env bash
# Run one command on a spot GPU in Google Cloud, copy results back, and always delete the VM.
#
#   cloud/run.sh bash scripts/l4_dev.sh                    # a whole experiment script
#   MACHINE=a2-ultragpu-1g GPU=nvidia-a100-80gb cloud/run.sh ...   # another GPU
#
# Settings (env vars): PROJECT (required: your Google Cloud project id), ZONES, MACHINE, NAME, DISK_GB,
# KEEP=1 to keep the VM,
# MAX_HOURS (default 6): the VM deletes itself after that long, whatever happens here,
# BUDGET_USD (default 400): no VM is created if its full lifetime could take the total past it (cloud/ledger.py).
set -euo pipefail

PROJECT=${PROJECT:?set PROJECT to your Google Cloud project id}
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
# The controller (cloud/controller.sh) is no GPU and does not count.
existing=$(gcloud compute instances list --project "$PROJECT" --filter="name != ${CONTROLLER:-slip-controller}" \
  --format="value(name,zone.basename(),status)")
[ -n "$existing" ] && { echo "refusing: an instance already exists in $PROJECT:"; echo "$existing"; exit 1; }
$LEDGER check "$MACHINE" "$MAX_HOURS"

cleanup() {
  # Runs on every exit (success, error, Ctrl-C): a forgotten GPU VM is the expensive failure mode.
  # Nothing in here may change the exit code: cloud/retry.sh reads it to tell a preemption from a failure.
  local code=$?
  set +e
  if [ -n "$ZONE" ] && [ "${KEEP:-0}" != 1 ]; then
    echo "== deleting $NAME"
    for try in 1 2 3; do                                     # retry: one API timeout must not leave a GPU running
      gcloud compute instances delete "$NAME" --zone "$ZONE" --project "$PROJECT" --quiet && break
      sleep 20
    done
    # Close the ledger entry only once the API says the VM does not exist. Any other failure (expired
    # login, network) proves nothing, and the entry stays open and is charged to the VM's deadline.
    local answer
    answer=$(gcloud compute instances describe "$NAME" --zone "$ZONE" --project "$PROJECT" 2>&1)
    case "$answer" in *"was not found"*) $LEDGER end "$NAME" ;; esac
  fi
  exit $code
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
[ -z "$ZONE" ] && { echo "no spot ${GPU:-nvidia-l4} available in: $ZONES"; exit 2; }

ssh() { gcloud compute ssh "$NAME" --zone "$ZONE" --project "$PROJECT" --quiet --command "$1"; }

# 2. Wait for SSH and the GPU driver.
for i in $(seq 1 30); do ssh "nvidia-smi -L" 2>/dev/null && break; sleep 10; done

# 3. Ship the code (tracked files, so no .venv/), install, run.
echo "== uploading code"
# Whatever earlier runs brought home goes up too (heads and checkpoints, data, result files), so a rerun
# after a preemption finds its finished steps and continues.
(cd "$ROOT" && { git ls-files; for d in runs data docs/results; do
    if [ -d $d ]; then find $d -type f -not -name '*.log' -not -path 'runs/cloud-*'; fi; done; } \
  | sort -u | tr '\n' '\0' | xargs -0 tar czf /tmp/$NAME.tgz)
gcloud compute scp /tmp/$NAME.tgz "$NAME":~/code.tgz --zone "$ZONE" --project "$PROJECT" --quiet
rm -f /tmp/$NAME.tgz                         # with trained heads inside it is gigabytes, and one is left per VM
ssh "mkdir -p slipstream && tar xzf code.tgz -C slipstream && curl -LsSf https://astral.sh/uv/install.sh | sh"
echo "== running: $CMD"
# nohup + log file: a dropped SSH connection doesn't kill the run; we poll the log until it finishes.
# The job goes up as a script file, so there's no escaping inside escaping on the command line.
# The VM gets a tarball without .git, so the commit travels as a variable and lands in every result file.
COMMIT=${SLIPSTREAM_COMMIT:-}                # set by the controller, whose checkout is only a snapshot
if [ -z "$COMMIT" ]; then
  COMMIT=$(git -C "$ROOT" rev-parse --short HEAD)
  [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] && COMMIT="$COMMIT-dirty"
fi
JOB_FILE=/tmp/$NAME-job.sh
cat > "$JOB_FILE" <<JOB
#!/bin/bash
cd ~/slipstream
export PATH=\$HOME/.local/bin:\$PATH HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SLIPSTREAM_COMMIT=$COMMIT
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
  # Only files changed since the last pull travel: head checkpoints are large and most of them are old.
  ssh "cd slipstream && mkdir -p runs data docs/results && touch ~/.pull-now && \\
       { [ -f ~/.pulled ] || touch -d @0 ~/.pulled; } && \\
       { find runs data docs/results -type f -newer ~/.pulled -print0; printf 'run.log\\0'; } | tar czf ~/runs.tgz --null -T - && \\
       mv ~/.pull-now ~/.pulled" || return 0
  gcloud compute scp "$NAME":~/runs.tgz /tmp/$NAME-runs.tgz --zone "$ZONE" --project "$PROJECT" --quiet || return 0
  mkdir -p "$ROOT/runs/cloud-logs"
  tar xzf /tmp/$NAME-runs.tgz -C "$ROOT" || return 0          # a failed pull is retried at the next one
  rm -f /tmp/$NAME-runs.tgz
  mv "$ROOT/run.log" "$ROOT/runs/cloud-logs/$NAME.log" || true
}

# 4. Poll until the job writes its exit code. A VM that disappears first (preemption, its lifetime) is a
# different outcome from a finished job, and is reported as one.
i=0
while true; do
  sleep 60
  i=$((i + 1))
  status=$(gcloud compute instances describe "$NAME" --zone "$ZONE" --project "$PROJECT" --format='value(status)' 2>/tmp/$NAME-describe.err) \
    || { grep -q "was not found" /tmp/$NAME-describe.err && status=GONE || status=UNREACHABLE; }
  if [ "$status" = UNREACHABLE ]; then
    # The API did not answer (an expired login, the network). The VM may well be running and the job with
    # it, so this is not a preemption. After ten minutes of it, stop and say so.
    unreachable=$((${unreachable:-0} + 1))
    [ $unreachable -lt 10 ] && continue
    echo "== UNREACHABLE: cannot ask the cloud API about $NAME in $ZONE (see below). The VM may still be running;"
    echo "== it deletes itself $MAX_HOURS h after its start. Fix the access (gcloud auth login), then run the"
    echo "== same command again once cloud/status.sh shows no instance."
    cat /tmp/$NAME-describe.err
    exit 6
  fi
  unreachable=0
  if [ "$status" != RUNNING ]; then
    echo "== INCOMPLETE: the VM is $status before the job finished. Results are partial."
    echo "== Run the same command again; finished steps are skipped."
    exit 3
  fi
  ssh "tail -n 2 slipstream/run.log" || true                # a flaky SSH round is not a reason to stop
  ssh "grep -q '^EXIT=' slipstream/run.log" 2>/dev/null && break || true
  [ $((i % 10)) = 0 ] && pull                               # every 10 min: a preemption loses at most one step
done

echo "== downloading results"
pull
LOG="$ROOT/runs/cloud-logs/$NAME.log"
code=$(grep '^EXIT=' "$LOG" 2>/dev/null | tail -n 1 | cut -d= -f2 || true)
[ -z "$code" ] && { echo "== INCOMPLETE: the job finished but its results could not be downloaded"; exit 4; }
echo "== job finished with exit code $code"
exit "$code"
