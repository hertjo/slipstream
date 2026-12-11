#!/usr/bin/env bash
# Everything that has to be true on the GPU before the Qwen3-8B runs: tests, parity in bf16, our plain
# decoding speed next to transformers and vLLM, the head benchmark on the faster baseline, and whether
# the 8B target fits.
#
#   MAX_HOURS=5 cloud/run.sh bash scripts/preflight_l4.sh
#
# Each step writes its own file under docs/results/preflight/ and is skipped when that file exists, so a
# rerun after a preemption continues. A failing step is recorded and the script goes on: the point is a
# complete picture, not a clean exit.
set -uo pipefail
OUT=docs/results/preflight
mkdir -p $OUT
SMALL=Qwen/Qwen3-0.6B MID=Qwen/Qwen3-1.7B BIG=Qwen/Qwen3-8B
HEAD=runs/head-0.6b-chat-20k

step() {                                   # step <result file> <command...>
  local result=$1; shift
  [ -f "$result" ] && { echo "== have $result"; return; }
  echo "== $*"
  "$@" || echo "FAILED: $*" | tee -a $OUT/failures.txt
}

# 1. The test suite on CUDA, the bf16 parity test, and the sampling test with real models.
[ -f $OUT/pytest.txt ] || { SLIPSTREAM_SAMPLES=1500 SLIPSTREAM_REPORT=$OUT/bf16-parity.json \
  python -m pytest -q -rA 2>&1 | tail -n 60 > $OUT/pytest.partial; mv $OUT/pytest.partial $OUT/pytest.txt; }
tail -n 3 $OUT/pytest.txt

# 2. Plain decoding next to the outside anchors, same prompts and token counts.
uv venv -q .venv-gen && uv pip install -q --python .venv-gen vllm datasets
vllm() { VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONPATH=. .venv-gen/bin/python "$@"; }
for model in $SMALL $MID $BIG; do
  tag=$(basename $model)
  step $OUT/anchors-$tag-ours.json python -m slipstream.bench.anchors --model $model --engine ours --out $OUT/anchors-$tag-ours.json
  step $OUT/anchors-$tag-transformers.json python -m slipstream.bench.anchors --model $model --engine transformers --out $OUT/anchors-$tag-transformers.json
  step $OUT/anchors-$tag-vllm.json vllm -m slipstream.bench.anchors --model $model --engine vllm --out $OUT/anchors-$tag-vllm.json
done

# 3. The head benchmark again, now against the faster plain path.
step $OUT/head-0.6b.json python -m slipstream.bench.run --target $SMALL --head $HEAD \
  --domains chat code --n 20 --max-new 192 --temperature 0 1 --out $OUT/head-0.6b.json

# 4. Does the 8B target fit for decoding and for head training?
step $OUT/memory-8b.json python -m slipstream.bench.memory --target $BIG --out $OUT/memory-8b.json

# 5. How fast the 8B target writes training data through vLLM (500 prompts stand in for 20k).
step $OUT/datagen-8b.meta.json vllm -m slipstream.train.data --target $BIG --domain chat --n 500 \
  --max-new 256 --engine vllm --out $OUT/datagen-8b.jsonl

[ -f $OUT/failures.txt ] && { echo "== failures"; cat $OUT/failures.txt; }
echo "== preflight done"
