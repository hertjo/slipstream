# Plan

Slipstream is a speculative decoding engine written from scratch in PyTorch, with one question on top: what
happens to a draft model when the traffic it was trained for changes, and can it keep up by learning from the
verification work the server already does?

## Status

Finished. The engine, the draft head, the online learner, the chat window and the budget-guarded cloud runner
are built and tested (46 tests, also on the GPU), and the experiments ran on Qwen3-8B on one L4: speed against
plain decoding on four prompt sets, the two training ablations, and two drift streams with a frozen head, a
learning head and one with replay. The results are in `docs/results/8b/` and in the write-up; what was checked
before the runs is in [preflight.md](preflight.md), and each step, with its hours and cost, is logged in
[results/8b/RUNLOG.md](results/8b/RUNLOG.md). Not run: speed against batch size, a head without the fusion of
three layers, and the online-distilled draft-model baseline.

## The idea in one paragraph

A large model `p` generates one token per forward pass, and at batch size 1 that pass is bound by memory
bandwidth: the GPU reads all weights to produce a single token. Speculative decoding lets a cheap draft `q`
propose several tokens, and `p` checks all of them in one pass. A rejection rule decides how many to keep and
guarantees that the output has exactly the distribution of `p`. The speedup depends on how often `p` agrees
with `q`, and that agreement is learned from data. When the prompts shift (from chat to code, say) the draft
falls behind, acceptance drops, and the speedup goes with it. But every verification pass computes the target's
hidden states and next-token distributions at every drafted position. Those are exactly the training signal the
draft needs, and they cost nothing extra. Slipstream trains the draft head online on that signal and measures
how much speedup it recovers, how quickly, and what it costs.

## Prior work and what is new here

Learning the draft from served traffic has been done before.

- **Online speculative decoding** (Liu et al., ICML 2024, code public): distils a separate small draft model
  (LLaMA-160M for Vicuna-7B) on the queries it serves.
  - Its loss is forward KL. Reverse KL and JSD are mentioned without numbers.
  - Acceptance recovers after a change of domain.
  - The buffer is released after every update.
  - Forgetting is judged from a single figure.
  - The training cost is estimated in FLOPs and bandwidth, not measured in a serving loop.
- **A production report** (Baseten engineering blog, June 2026, no code): trains EAGLE-3-style drafts on live
  hidden states streamed to separate training nodes, for about 20% higher median acceptance. It publishes no
  drift, forgetting or cost analysis.

Slipstream is built against these, and each difference is something we measure rather than claim:

| | Earlier work | Slipstream |
|---|---|---|
| Draft | A separate model drafting chains | A head reading fused target features and drafting trees |
| Training signal | Target distributions at drafted tokens | The same plus target features, all produced by verification itself |
| Forgetting | Buffer dropped after each update; one figure | Recovery against forgetting as a stated trade-off (replay rate λ), measured both ways |
| Cost | Estimated, or a separate cluster | Updates on the serving GPU between decode steps, priced in tokens/s, with a break-even point |
| Loss | Forward KL | Forward KL against total variation, the quantity acceptance is |
| Baseline in E4 | none | An online-distilled draft model in the earlier style, on the same stream |

"Better" is only claimed where E4 and E5 show it. If the head adapts no faster than the online-distilled
draft model, that is the result.

## What gets built from scratch

Nothing in the decode path comes from an inference library. Hugging Face `transformers` appears only as the
reference in tests and for the tokenizer.

| Part | What it is |
|---|---|
| `model.py` | Qwen3 decoder (RMSNorm, rotary embeddings, grouped-query attention with QK-norm, SwiGLU), loaded from the safetensors files |
| `cache.py` | Preallocated KV cache with a fixed shape, so a draft step can be rolled back and the forward pass can be captured in a CUDA graph |
| `tree.py` | Draft trees: static shapes and dynamic expansion by draft confidence, the tree attention mask, positions, and the path gather after verification |
| `verify.py` | Acceptance rules: greedy, speculative sampling on a chain, and recursive rejection sampling over a tree |
| `head.py` | The draft head: fuses hidden states from three target layers, one decoder layer, the target's own `lm_head` |
| `decode.py` | Decode loops: plain, a separate draft model, the head on a chain and on a tree |
| `train/` | Self-distilled data, offline head training with training-time test, online adaptation |
| `bench/` | Timing with warm-up and CUDA synchronisation, bootstrap confidence intervals, the experiments below |

## Models and data

- **Target:** Qwen3-8B in non-thinking mode. Qwen3-0.6B and Qwen3-1.7B are the development targets on the Mac.
- **Draft model baseline:** Qwen3-0.6B, which shares the target's tokenizer.
- **Head training data:** prompts from UltraChat, with responses generated by the target itself. Training on
  the target's own outputs, not the dataset's, matters because the head has to predict `p`, not a human.
- **Evaluation:** MT-Bench (80 multi-turn prompts, the usual benchmark for this), HumanEval (code), GSM8K
  (math), MedQA (medical).
- **Drift stream:** held-out prompts in three phases, chat, then code, then medical, with the boundaries
  unknown to the server.

## Experiments

Every timing reports the GPU, the dtype, warm-up runs discarded, the number of timed runs, p50 and p95 per
token, and a 95% bootstrap interval for the speedup. Every speedup is against plain decoding in the same engine
with the same kernels, so the comparison isolates the algorithm. Hugging Face `generate` is reported once as an
outside anchor.

**E0. Correctness.**
- Logits match Hugging Face to within bf16 tolerance.
- Greedy speculative output is token-for-token identical to greedy plain decoding on every prompt.
- With sampling, the distribution of generated tokens matches the target's. Checked with a chi-squared test on
  small synthetic distributions where `p` is known exactly, and on the first few tokens of a real model with many
  samples.

**E1. Main table.** Plain decoding, draft model (chain), head (chain), head (static tree), head (dynamic tree).
Datasets × temperature 0 and 1. Metrics: mean accepted length τ (tokens per target pass), tokens/s, speedup.

**E2. Ablations.**
- Head input: last layer only, or three fused layers.
- Training-time test: with and without.
- Tree budget and depth.
- Loss: forward KL to `p`, against a loss on total variation, which is the quantity acceptance actually depends on.

**E3. Batch size (not run).** Speedup at batch sizes 1, 2, 4, 8, 16. Speculation buys back idle compute, so its
gain shrinks as batching fills that compute. The decode loop serves one request at a time, so this was left
out and is stated as a limitation.

**E4. Drift.** The drift stream with:
- the frozen head
- online updates on recent traffic only
- online updates mixed with replay of the original data
- a separate draft model (Qwen3-0.6B) distilled online in the earlier style, as the baseline to beat

Measured:
- τ per request over time
- the time to recover after each phase change (requests until τ is within 10% of its new steady state)
- forgetting: τ on a fixed set of held-out chat prompts, decoded with learning off before the stream and
  after every phase

How the learner works (`slipstream/train/online.py`, harness in `slipstream/bench/drift.py`):
- **What is stored per request:** the target's raw tapped states at every committed position (raw, so the
  fuse layer keeps training), the tokens, and per position the target's top 64 next-token probabilities.
  Rejected children of kept nodes are stored as (parent position, child token, label).
- **Label and loss:** the 64 stored tokens plus "any other token" as one outcome carrying the remaining
  mass. KL on these 65 outcomes is a lower bound on the full KL.
- **What an update trains on:** a stored request is treated like an offline training sequence, unrolled three
  steps deep, plus one row per rejected child.
- **Schedule:** a ring buffer of the last 32 requests; every 4 requests, 4 AdamW steps of 4 sequences each,
  with gradient clipping. Updates run between requests, not between decode steps.
- **Replay:** each sampled sequence is replaced by one from the original training file with probability λ.
  It needs a fresh target pass, which is timed separately from the gradient steps.
- **Long requests:** an update trains on the last 640 positions of a request, where the labels are.

Streams for the development pair (`scripts/l4_drift.sh`). A survey of the frozen chat-trained head on the Mac
(14 requests per domain, `docs/results/e4-dev-mac-survey.json`) gave τ 2.25 on chat, 2.19 on code, 1.85 on
medical questions, 1.93 on answers forced into JSON and 1.17 on answers in German. Code is no shift for this
head, so the planned stream (chat, code, medical, chat) is joined by a sharper one (chat, German, chat).

**E5. Cost of learning.** The overhead of online updates on tokens/s, with updates on a separate CUDA stream
between decode steps. Also: how many updates per request pay for themselves.

## The math the write-up derives

1. Why one decode step costs the same for 1 token and for ~60: arithmetic intensity and the roofline at batch
   size 1.
2. Speculative sampling preserves `p` exactly: accept `x ~ q` with probability `min(1, p(x)/q(x))`, otherwise
   resample from `norm(max(0, p − q))`, and the result is distributed as `p`.
3. The acceptance probability is `α = Σ_x min(p(x), q(x)) = 1 − TV(p, q)`.
4. Expected tokens per pass for a chain of `γ` drafts with i.i.d. acceptance: `(1 − α^{γ+1}) / (1 − α)`. The
   resulting speedup is `(1 − α^{γ+1}) / ((1 − α)(1 + γc))`, with `c` the cost of a draft step relative to a
   target step.
5. Recursive rejection sampling over the children of a tree node, and why it still preserves `p`.
6. Why forward KL is a proxy for acceptance, and what a total variation loss optimises instead.
7. Online learning under shift: replay as a mixture objective, and the bias it trades against forgetting.

## Hardware and budget

- **Laptop (Apple silicon, MPS):** the engine, the correctness tests on Qwen3-0.6B / 1.7B, and a tiny head
  trained end to end to test the pipeline before any GPU time.
- **One spot L4 (24 GB)** in Google Cloud for everything measured: the 8B target fits (15.3 GB), and at that
  size a pass on this card is bound by memory, which is the regime the method is for.
- **Budget:** a hard cap enforced by the runner (`cloud/ledger.py`); every VM has a lifetime and is deleted on
  every exit. The run order with hours is in [preflight.md](preflight.md).

## Risks

- **Python overhead hides the speedup.** Many small kernels per step can make the draft loop slower than the
  arithmetic suggests. Static shapes from day 1 keep CUDA graphs possible. Reporting the draft-step cost ratio
  `c` makes it visible when this happens.
- **The head trains worse than published heads.** The comparison that matters is internal: frozen against
  adaptive under drift. A head below published τ still answers the question. Published numbers are quoted for
  context only, never as a baseline we claim to beat.
- **Online updates destabilise the head.** The update size is capped and replay is mixed in. If τ ever drops
  below the frozen head's, that is reported as a result.
- **Spot preemption.** Runs checkpoint every few minutes and resume.

## Frozen for the Qwen3-8B round

The checks behind this are in [preflight.md](preflight.md), with the run order and its hours.

- **Hardware:** one spot L4 (24 GB), runs one after the other. The roofline for the L4 is in the pre-flight
  (50.5 ms per pass, a cap of about 20 tokens per second).
- **E2, kept:** training depth (main head unrolled 5 tokens deep, ablation head with depth 1), and the loss
  (total variation as a short fine-tune of the main head, against further KL updates of the same length).
- **E2, dropped:** the head that reads only the last layer.
- **E3, dropped:** speedup against batch size. The decode loop serves one request at a time; this is a stated
  limitation of the results.
- **E4:** the headline stream is chat → German → chat with 3 seeds; the second is chat → code → medical → chat
  with 1 seed. Policies: frozen, recent, replay (λ = 0.3). The online-distilled draft model baseline runs only
  if the hours allow, and the write-up says so if it did not.
- **Training recipe:** each unroll step's loss is a mean over 128 uniformly drawn positions (unbiased), and
  sequences are cut to 512 tokens, so that a depth-5 update fits next to the 8B target on the card.
