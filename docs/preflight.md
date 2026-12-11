# Pre-flight for the Qwen3-8B runs

What was checked before any long run, with the evidence for each item. Everything ran on one spot L4
(`g2-standard-8`, 24 GB) on 2026-12-10. Result files are in `docs/results/preflight/`.

**Verdict.** Ready. Head training did not fit next to the 8B target at first; two changes fixed that, see
[Head training memory](#head-training-memory).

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
| Head training fits | Depth 5 at 640 tokens peaks at 19.8 of 22.0 GB, KL and TV alike | `preflight/memory-8b-fixed-*.json` |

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

## Head training memory

The target takes 15.3 GB. The head's fp32 weights, gradients and two Adam moments take another 4.4 GB, which
left about 2 GB for activations, most of them vocabulary-sized. As first written, a depth-5 update fitted only
up to 320 tokens (half of the training sequences are longer) and the total-variation loss not at all
(`preflight/memory-8b-depth5-*.json`).

Two changes, then measured again on the L4 (22.0 GB usable):

1. The loss of each unroll step is a mean over 128 anchors drawn uniformly without replacement, a fresh draw
   per step (`--positions`, 0 for all). The mean over a uniform subset is an unbiased estimate of the mean over
   all anchors, so the expected gradient is the same; `tests/test_subset_loss.py` checks that a subset that is
   everything changes nothing and that the mean of 60 draws matches the full loss. 128 because a 512-token
   sequence has about 450 anchors: the vocabulary-sized tensors shrink to under a third, and each update still
   averages 16 sequences x 5 steps x 128 positions. The training curves (top-1 agreement on 32 held-out
   sequences) use 128 fixed anchors per step as well.
2. The target's embedding table is only looked up, so it sits on the CPU while a head trains (1.2 GB).

| Unroll depth | Loss | 448 tokens | 512 | 640 |
|---|---|---|---|---|
| 1 | KL | 19.3 GB, 0.38 s | 19.3 GB, 0.40 s | 19.3 GB, 0.48 s |
| 5 | KL | 19.3 GB, 0.80 s | 19.4 GB, 0.82 s | 19.8 GB, 0.98 s |
| 5 | TV | 19.4 GB, 0.80 s | 19.6 GB, 0.82 s | 19.9 GB, 0.99 s |

Training runs at 512 tokens (5% of the sequences are longer and get cut). A sequence that still runs out of
memory is skipped and counted in `train.json` instead of ending the run.

## Frozen run order

One L4, one run after the other. Hours come from the timings above; dollars use the ledger's rate of $0.90
per hour (on demand, an upper bound for spot).

| # | Step | Hours | Dollars |
|---|---|---|---|
| 1 | Data: 20k chat prompts answered by the 8B target, vLLM at 767 tokens/s | 1.7 | 2 |
| 2 | Main head, unroll depth 5, 20k sequences at 0.82 s plus curves | 5.0 | 5 |
| 3 | Ablation (a): head with depth 1 | 2.4 | 2 |
| 4 | Ablation (b): TV fine-tune and KL for the same number of updates (a quarter epoch each) | 2.5 | 2 |
| 5 | E1: plain, draft model and head, chain and tree; MT-Bench, code, math, medical; greedy and sampled; 40 prompts | 5.7 | 5 |
| 6 | E2: main head and the three ablation heads on MT-Bench | 2.6 | 2 |
| 7 | E4 headline stream, chat → German → chat; frozen, recent, replay (λ = 0.3); 3 seeds | 10 | 9 |
| 8 | E4 second stream, chat → code → medical → chat; same policies; 1 seed | 4.2 | 4 |
| 9 | Optional: a separate draft model distilled online, headline stream, 3 seeds | 4.5 | 4 |
| | Start-up per VM (8B download, environments), preemptions: about 15% | 5.5 | 5 |
| | **Total** | **about 44** | **about 40** |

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
