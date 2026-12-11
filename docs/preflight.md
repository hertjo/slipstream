# Pre-flight for the Qwen3-8B runs

What was checked before any long run, with the evidence for each item. Everything ran on one spot L4
(`g2-standard-8`, 24 GB) on 2026-12-10. Result files are in `docs/results/preflight/`.

**Verdict.** Decoding, benchmarking, data generation, resuming and the budget guard are ready. Head training is
not ready as planned: with the 8B target on a 24 GB card, a depth-5 unroll fits only up to 320 tokens and the
total-variation loss does not fit at all. See [Open problem](#open-problem-head-training-memory) before
starting step 2 of the run order.

## Checklist

| Item | Result | Evidence |
|---|---|---|
| Budget cap | No VM starts if its whole lifetime could pass `BUDGET_USD` (400), or if an instance exists | `cloud/ledger.py`; refusal tested with `BUDGET_USD=3` |
| VM lifetime | Every VM has `--max-run-duration` and deletes itself | `cloud/run.sh` |
| Finished or vanished | Runner exits with the job's code, 3 if the VM disappears first, 4 if results cannot be fetched | rehearsal: first run exited 3 |
| Commit in results | `SLIPSTREAM_COMMIT` travels with the job; result files record it | `rehearsal/e1.json`: `"commit": "0717824"` |
| Tests on CUDA | 37 passed on the L4 | `preflight/pytest.txt` |
| bf16 parity | Our bf16 logits are exactly as far from the fp32 reference as the reference's own bf16 logits (0.698), top-1 100% | `preflight/bf16-parity.json` |
| Sampling, real models | Speculative openings match plain sampling (chain and tree); unchecked drafts are rejected at p < 1e-6 | `tests/test_sampling.py`, 1500 samples each |
| Plain decoding speed | At or above `transformers` at every size; 92% of vLLM at 8B | table below |
| 8B loads and decodes | Untied output layer handled; 15.3 GB loaded, 17.5 GB peak with head and trees | `preflight/memory-8b*.json` |
| 8B data generation | 767 tokens/s through vLLM | `preflight/datagen-8b.meta.json` |
| Resume after preemption | Training resumed at update 51 of 185; data and finished benchmark cells were reused | `scripts/rehearse.sh`: REHEARSAL PASSED |
| Head training fits | **No**, see below | `preflight/memory-8b-depth5-*.json` |

## Plain decoding next to known engines

Tokens per second for one request, greedy, bf16, same prompts, measured by differencing a 16-token and a
144-token generation (`slipstream/bench/anchors.py`).

| Target | ours, before | ours, now | transformers | vLLM |
|---|---|---|---|---|
| Qwen3-0.6B | 21 | 26.9 | 23.9 | 173.0 |
| Qwen3-1.7B | not measured | 25.7 | 22.9 | 68.3 |
| Qwen3-8B | not measured | 15.3 | 15.1 | 16.7 |

What changed in the engine: cache lengths are Python ints, rows are written by slice, the one-token step runs
without a mask, a chain's kept path copies nothing, greedy verification takes an argmax, rotary angles are
looked up once per pass, tree bookkeeping stays in Python.

What this says. For small targets a pass is dominated by Python and kernel-launch overhead (about 37 ms for
0.6B, where vLLM needs 6 ms), and removing the avoidable part bought 25%, not more. For the 8B target on an L4
a pass is bound by memory: the floor is 50.5 ms (below), we take 65 ms, vLLM 60 ms. The baseline of the
planned experiments is therefore within 8% of a production engine. Speedups measured on the small targets are
against a slow baseline and stay labelled as development numbers.

CUDA graphs (ticket #11) were not done. At 8B on this card they could recover at most the 15 ms between our
pass and the floor, shared by baseline and speculative runs alike. The plan if they are wanted later: capture
the one-token target step at fixed cache length buckets, and the head's draft pass per frontier width, with
`torch.cuda.CUDAGraph`; the cache already has fixed shapes, and lengths would have to move from Python ints
back into tensors that the captured graph reads.

The RMSNorm fp32 detour: without it our bf16 logits are 0.580 from the fp32 reference instead of 0.698, top-1
unchanged. It is kept because it reproduces the reference implementation's arithmetic exactly.

Head benchmark on the faster baseline (Qwen3-0.6B, head trained on 20k chat sequences, 20 prompts):

| Prompts | Chain | Tree |
|---|---|---|
| chat, greedy | 1.11x [1.03, 1.22] | 1.43x [1.32, 1.55] |
| chat, sampled | 0.96x [0.91, 1.01] | 1.17x [1.10, 1.24] |
| code, greedy | 1.11x [1.08, 1.15] | 1.41x [1.36, 1.45] |
| code, sampled | 1.05x [1.02, 1.07] | 1.34x [1.29, 1.40] |

## Roofline for the L4

Qwen3-8B has 8.19 B parameters; a pass reads 7.57 B of them (the embedding table is looked up, not read),
15.1 GB in bf16. The L4 has 300 GB/s of memory bandwidth (24 GB GDDR6 on a 192-bit bus). Its dense FP16 peak
is taken as 121 TFLOP/s, half the 242 its listings quote with sparsity; this figure is not from an NVIDIA
datasheet and should be confirmed before it goes in the paper.

| | L4 | H100 (the paper's example) |
|---|---|---|
| Floor per pass, 2P/β | 50.5 ms | 4.5 ms |
| Plain decoding cap | 19.8 tokens/s | 221 tokens/s |
| Ridge N* = φ/β | about 403 | about 295 |
| Measured plain decoding | 15.3 tokens/s (77% of the cap) | not available |

## Open problem: head training memory

Measured peak memory of one training update with the 8B target (22.0 GB usable):

| Unroll depth | Loss | 320 tokens | 384 | 448 | 512 |
|---|---|---|---|---|---|
| 1 | KL | | | 20.5 GB, 0.40 s | |
| 3 | KL | | 20.5 GB | | 21.3 GB |
| 5 | KL | 20.9 GB, 0.69 s | does not fit | does not fit | does not fit |
| 5 | TV | does not fit | does not fit | does not fit | does not fit |

The target takes 15.3 GB. The head's fp32 weights, gradients and two Adam moments take another 4.4 GB, which
leaves about 2 GB for activations, most of them vocabulary-sized. Half of the training sequences are longer
than 320 tokens (median 334, 8% above 448). A leaner form of the divergence is already in (same value and
gradient) and gained 0.1 GB.

Ways out, none of them done:

1. Keep the target's embedding table on the CPU during training (a lookup, 1.2 GB freed). Changes nothing in
   the method.
2. Compute the loss on a random subset of positions per sequence. Cuts the vocabulary-sized activations in
   proportion. A small change to the training recipe, to be stated.
3. Train the main head at depth 3 and 448 tokens, which fits today. Changes ablation (a) to depth 3 against 1.
4. Keep depth 5 and cut sequences to 320 tokens. Fits with 1.1 GB to spare; truncates 55% of the sequences.

Options 1 and 2 together should make depth 5 at 448 tokens and the TV fine-tune fit; that needs one more
10-minute measurement (`scripts/timing_8b.sh`) to confirm. Until one is chosen, `scripts/experiments.sh`
defaults to option 4 for KL, and its TV step would skip every sequence. Training now skips and counts a
sequence that runs out of memory instead of crashing, so the count is visible in `train.json`.

## Frozen run order

One L4, one run after the other. Hours come from the timings above; dollars use the ledger's rate of $0.90
per hour (on demand, an upper bound for spot).

| # | Step | Hours | Dollars |
|---|---|---|---|
| 1 | Data: 20k chat prompts answered by the 8B target, vLLM at 767 tokens/s | 1.7 | 2 |
| 2 | Main head, unroll depth 5, 20k sequences at 0.69 s plus curves | 4.2 | 4 |
| 3 | Ablation (a): head with depth 1 | 2.4 | 2 |
| 4 | Ablation (b): TV fine-tune and KL for the same number of updates (a quarter epoch each) | 2.1 | 2 |
| 5 | E1: plain, draft model and head, chain and tree; MT-Bench, code, math, medical; greedy and sampled; 40 prompts | 5.7 | 5 |
| 6 | E2: main head and the three ablation heads on MT-Bench | 2.6 | 2 |
| 7 | E4 headline stream, chat → German → chat; frozen, recent, replay (λ = 0.3); 3 seeds | 10 | 9 |
| 8 | E4 second stream, chat → code → medical → chat; same policies; 1 seed | 4.2 | 4 |
| 9 | Optional: a separate draft model distilled online, headline stream, 3 seeds | 4.5 | 4 |
| | Start-up per VM (8B download, environments), preemptions: about 15% | 5.5 | 5 |
| | **Total** | **about 43** | **about 39** |

Steps 1 to 6 are `scripts/experiments.sh`. Steps 7 to 9 use the drift harness from the `online` branch; their
hours assume 150 requests per phase at 128 tokens and are the least certain numbers here. E5, the cost of
learning, is read from the learning time those runs log. E3 is not in this round (below).

If the total passes 50 hours, cut in this order: step 9, then step 8, then the sampled half of E1 on math and
medical, then the KL half of step 4.

Decisions for this round:

- Kept ablations: training depth (5 against 1), and the loss (TV as a short fine-tune of the main head,
  against further KL updates of the same length).
- Dropped: the head that reads only the last layer.
- Dropped: E3, speedup against batch size. The decode loop serves one request at a time and batched decoding
  is days of work. It is a stated limitation of the results, not a pending item.
- The online-distilled draft model baseline runs only if the hours allow; otherwise the write-up says it was
  not run.

## Open risks

- Spot L4 capacity: two of five launches today found no L4 in the first five zones. The runner tries 18.
- Adam's moments are not checkpointed. After a preemption the learning rate warms up again over 50 updates;
  `train.json` lists the updates where that happened.
- The ledger charges the on-demand rate, so it over-counts. $6.11 of $400 is used, $2.99 of it by this
  pre-flight.
- The dev benchmark of the afternoon lost its last domain to a preemption (`docs/results/l4-0.6b.json` has no
  medical rows). The runner now reports that case, and the benchmark resumes by cell.
- The L4's FP16 peak used in the roofline is unconfirmed.
