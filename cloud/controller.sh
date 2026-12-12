#!/usr/bin/env bash
# A small always-on VM that drives the GPU runs, so a long sequence does not depend on a laptop staying
# open or on a login that expires. It runs cloud/retry.sh in tmux and keeps the pulled results on its disk.
#
#   PROJECT=my-project cloud/controller.sh create                 # make the VM (about 2 cents an hour)
#   PROJECT=my-project cloud/controller.sh start <job> [args]     # ship this checkout, run the job there
#   PROJECT=my-project cloud/controller.sh status                 # the tail of its log, and its ledger
#   PROJECT=my-project cloud/controller.sh fetch                  # bring results and ledger entries home
#                                                                 # (WEIGHTS=1: the trained heads as well)
#   PROJECT=my-project cloud/controller.sh delete                 # remove it (fetch first)
#
# The job is anything cloud/retry.sh takes, e.g. `bash scripts/experiments.sh`. When the job has finished,
# the controller stops itself; a stopped VM keeps its disk and costs almost nothing. If the job could not
# be finished, the controller stays up and says so in its log.
#
# The controller uses the project's default compute service account through its metadata server
# (--scopes=cloud-platform): no keys are created and no IAM binding is changed. It holds no GitHub
# credentials, so nothing leaves it except through `fetch`.
set -euo pipefail
: "${PROJECT:?set PROJECT to the cloud project}"
NAME=${CONTROLLER:-slip-controller}
ZONE=${CONTROLLER_ZONE:-us-central1-a}
MACHINE=${CONTROLLER_MACHINE:-e2-small}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LEDGER="python3 $ROOT/cloud/ledger.py"
ssh() { gcloud compute ssh "$NAME" --zone "$ZONE" --project "$PROJECT" --quiet --command "$1"; }

case "${1:-}" in
create)
  gcloud compute instances create "$NAME" --project "$PROJECT" --zone "$ZONE" --machine-type "$MACHINE" \
    --image-family debian-12 --image-project debian-cloud --boot-disk-size 50GB \
    --scopes cloud-platform --labels purpose=run-controller --quiet
  $LEDGER start "$NAME" "$MACHINE" "$ZONE" 240              # ten days at most; `delete` closes the entry
  for i in $(seq 1 30); do ssh "true" 2>/dev/null && break; sleep 10; done
  ssh "sudo apt-get -qq update && sudo apt-get -qq install -y git tmux python3 >/dev/null && gcloud --version | head -n 1"
  ;;
start)
  shift
  [ $# -gt 0 ] || { echo "usage: cloud/controller.sh start <job> [args]"; exit 1; }
  # The checkout travels as a tarball: tracked files, plus what earlier runs brought home, so the job
  # skips finished steps. On the controller it becomes a repository of its own, because the runner lists
  # the files to ship with git. The real commit goes along as a variable for the result files.
  COMMIT=$(git -C "$ROOT" rev-parse --short HEAD)
  [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] && COMMIT="$COMMIT-dirty"
  (cd "$ROOT" && { git ls-files; for d in runs data docs/results; do
      if [ -d $d ]; then find $d -type f -not -name '*.log'; fi; done; } \
    | sort -u | tr '\n' '\0' | xargs -0 tar czf /tmp/$NAME-code.tgz)
  gcloud compute scp /tmp/$NAME-code.tgz "$NAME":~/code.tgz --zone "$ZONE" --project "$PROJECT" --quiet
  # What the controller has recorded and produced so far comes home first: the new snapshot replaces its
  # checkout, and the budget below must include its spending.
  if ssh "test -d slipstream/runs"; then "$0" fetch; fi
  # Trained heads and generated data may exist only on the controller (a fetch leaves the weights there),
  # so they are set aside and put back as hard links (no second copy on the disk): the new snapshot wins
  # wherever both have a file.
  ssh "rm -rf kept && mkdir kept && { mv slipstream/runs slipstream/data kept/ 2>/dev/null; true; } \
       && rm -rf slipstream && mkdir slipstream && tar xzf code.tgz -C slipstream \
       && { cp -rln kept/. slipstream/ 2>/dev/null; true; } && rm -rf kept && cd slipstream \
       && git init -q && git add -A . >/dev/null 2>&1 && git -c user.name=controller -c user.email=controller@localhost commit -qm snapshot"
  cat > /tmp/$NAME-drive.sh <<DRIVE
#!/bin/bash
# Runs on the controller: the job, then the controller stops itself.
cd ~/slipstream
export PROJECT=$PROJECT SLIPSTREAM_COMMIT=$COMMIT CONTROLLER=$NAME BUDGET_USD=${BUDGET_USD:-400}
export SPENT_ELSEWHERE=$($LEDGER spent)
export MAX_HOURS=${MAX_HOURS:-12} PREFIX=${PREFIX:-slip}
cloud/retry.sh $* > ~/drive.log 2>&1
code=\$?
echo "DRIVE_EXIT=\$code" >> ~/drive.log
# Only a finished job stops the controller. After anything else it stays up with its log and state, so
# the reason can be read and the job started again.
if [ \$code = 0 ]; then
  gcloud compute instances stop $NAME --zone $ZONE --project $PROJECT --quiet
else
  echo "== NOT FINISHED (exit code \$code). The controller stays up. Read ~/drive.log, fix the cause, and start the job again." >> ~/drive.log
fi
DRIVE
  gcloud compute scp /tmp/$NAME-drive.sh "$NAME":~/drive.sh --zone "$ZONE" --project "$PROJECT" --quiet
  ssh "tmux kill-session -t drive 2>/dev/null; tmux new-session -d -s drive 'bash ~/drive.sh'"
  echo "started on $NAME: $*"
  ;;
status)
  # The total includes what the laptop had spent when the job was started, as the job's own guard does.
  ssh "tail -n ${LINES_SHOWN:-12} ~/drive.log; eval \$(grep '^export SPENT_ELSEWHERE' ~/drive.sh); cd slipstream && python3 cloud/ledger.py total | tail -n 4"
  ;;
fetch)
  # Results, heads, data and logs come home; the controller's ledger lines are added to the local ledger.
  # Head weights (a gigabyte each for a large target) stay on the controller unless WEIGHTS=1 asks for them.
  skip="--exclude=*.safetensors"; [ "${WEIGHTS:-0}" = 1 ] && skip=""
  ssh "cd slipstream && tar czf ~/home.tgz $skip runs data docs/results 2>/dev/null; cp ~/drive.log ~/slipstream-drive.log"
  gcloud compute scp "$NAME":~/home.tgz /tmp/$NAME-home.tgz --zone "$ZONE" --project "$PROJECT" --quiet
  gcloud compute scp "$NAME":~/slipstream-drive.log "$ROOT/runs/cloud-logs/controller-drive.log" --zone "$ZONE" --project "$PROJECT" --quiet
  # A fresh folder every time: files left from an earlier fetch would come back as if they were new.
  rm -rf /tmp/$NAME-home && mkdir -p /tmp/$NAME-home && tar xzf /tmp/$NAME-home.tgz -C /tmp/$NAME-home
  $LEDGER merge /tmp/$NAME-home/runs/cloud-ledger.jsonl
  rm -f /tmp/$NAME-home/runs/cloud-ledger.jsonl
  (cd /tmp/$NAME-home && tar cf - .) | (cd "$ROOT" && tar xf -)
  echo "fetched into $ROOT"
  ;;
delete)
  gcloud compute instances delete "$NAME" --zone "$ZONE" --project "$PROJECT" --quiet
  $LEDGER end "$NAME"
  ;;
*)
  sed -n '2,16p' "$0"; exit 1 ;;
esac
