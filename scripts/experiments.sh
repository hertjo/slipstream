#!/usr/bin/env bash
# The offline experiments for one target, in their fixed order: data, the main head, the ablation heads,
# the speed table (E1) and the ablations (E2). The drift experiment (E4, E5) has its own harness.
#
#   MAX_HOURS=12 cloud/run.sh bash scripts/experiments.sh                          # Qwen3-8B, full size
#   TARGET=Qwen/Qwen3-0.6B TAG=rehearsal N_TRAIN=300 N_EVAL=4 MAX_NEW=64 \
#     cloud/run.sh bash scripts/experiments.sh                                     # a rehearsal in minutes
#
# Every step skips work that is already done, and training resumes from its last checkpoint, so after a
# preemption the same command continues where the run stopped.
set -euo pipefail
TARGET=${TARGET:-Qwen/Qwen3-8B}
DRAFT=${DRAFT:-Qwen/Qwen3-0.6B}              # the separate draft model of the baseline rows
TAG=${TAG:-8b}
N_TRAIN=${N_TRAIN:-20000}                    # training prompts
N_EVAL=${N_EVAL:-40}                         # held-out prompts per domain
MAX_NEW=${MAX_NEW:-192}                      # tokens generated per evaluation prompt
MAX_LEN=${MAX_LEN:-320}                      # training sequences are cut to this many tokens. With Qwen3-8B
                                             # on a 24 GB card a depth-5 update fits at 320 and not at 384
                                             # (docs/preflight.md, open problem)
DEPTH=${DEPTH:-5}                           # drafted tokens the main head is unrolled over in training
TUNE_EPOCHS=${TUNE_EPOCHS:-0.25}             # length of the two fine-tunes
CHECKPOINT_MINUTES=${CHECKPOINT_MINUTES:-10}  # a preemption loses at most this much training
DATA=data/chat-$TAG.jsonl
RESULTS=docs/results/$TAG
mkdir -p $RESULTS

# 1. Training data: the target's own replies to chat prompts, generated with vLLM in its own environment.
if [ ! -f "${DATA%.jsonl}.meta.json" ]; then
  uv venv -q .venv-gen && uv pip install -q --python .venv-gen vllm datasets
  VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONPATH=. .venv-gen/bin/python -m slipstream.train.data \
    --target $TARGET --domain chat --n $N_TRAIN --max-new 256 --engine vllm --out $DATA
fi

train() {                                    # train <name> <extra arguments...>
  local out=runs/head-$TAG-$1; shift
  [ -f $out/head.safetensors ] || python -m slipstream.train.offline --target $TARGET --data $DATA \
    --out $out --epochs 1 --accumulate 16 --max-len $MAX_LEN --checkpoint-minutes $CHECKPOINT_MINUTES "$@"
}

# 2. The main head, trained five drafted tokens deep.
train main --steps $DEPTH

# 3. One head per ablation, each differing from the main one in a single thing.
train no-unroll --steps 1                    # no training-time test
# The loss: total variation as a short fine-tune of the main head, next to the same number of further
# updates with the divergence, so the comparison is between losses and not between training lengths.
train tv      --steps $DEPTH --init runs/head-$TAG-main --epochs $TUNE_EPOCHS --lr 1e-4 --loss tv
train kl-more --steps $DEPTH --init runs/head-$TAG-main --epochs $TUNE_EPOCHS --lr 1e-4 --loss kl

# 4. E1: plain decoding, a draft model and the main head, on every domain, greedy and sampled.
python -m slipstream.bench.run --target $TARGET --draft-model $DRAFT --head runs/head-$TAG-main \
  --domains mtbench code math medical --n $N_EVAL --max-new $MAX_NEW --temperature 0 1 --out $RESULTS/e1.json

# 5. E2: the ablation heads next to the main one, on the chat benchmark.
python -m slipstream.bench.run --target $TARGET --head runs/head-$TAG-main --head runs/head-$TAG-no-unroll \
  --head runs/head-$TAG-tv --head runs/head-$TAG-kl-more \
  --domains mtbench --n $N_EVAL --max-new $MAX_NEW --temperature 0 1 --out $RESULTS/e2.json
echo "== experiments done"
