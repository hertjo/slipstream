# Run log

One row of facts per step: when, on which VM, from which commit, how long, what it cost at the ledger's
rate ($0.90 per hour, an upper bound for spot), and what went wrong. Times are local (US Eastern).

| # | Step | VM | Commit | Start | End | Hours | Dollars | Notes |
|---|---|---|---|---|---|---|---|---|
| 0a | GPU tests and dev drift, first try | slip-dev-1211-0014 | ba93858 | 12-11 00:14 | 00:35 | 0.34 | 0.31 | Preempted during the tests; nothing usable came back. Added `cloud/retry.sh`. |
| 0b | GPU tests (46 passed) and dev drift on Qwen3-0.6B, both streams, 60 requests per phase | slip-dev-1211-0035 | 3067224 | 12-11 00:35 | 03:00 | 2.40 | 2.16 | Finished. Results in `docs/results/dev/`. See the note below. |
| 0c | Long German phase (40, 600, 40 requests), Qwen3-0.6B, default learning rate: all three policies | slip-long-1211-0302 | 14330cd | 12-11 03:02 | 06:35 | 3.56 | 3.20 | Preempted after the three policies were done; `e4-german-long.json` is complete. |
| 0d | The same at a fifth of the learning rate, recent and replay | slip-long-1211-0637 | 14330cd | 12-11 06:38 | unknown | 6.00 (charged) | 5.40 | The gcloud login expired at 08:02 while the VM ran. `recent` came back; `replay` did not. The runner took the failed API call for a vanished VM; it now tells the two apart (exit 6). The VM deletes itself at 12:38 at the latest and is charged to that deadline. The run stopped there until the login was renewed. |
| 1a | The 8B sequence (`scripts/sequence_8b.sh`), started from the laptop | slip-8b-1211-1556 | 95429d6 | 12-11 15:56 | 16:07 | 0.18 | 0.17 | Stopped by hand at a step boundary to hand the run to the controller. |
| 1b | The same, under the controller | slip-8b-1211-2108 | 95429d6 | 12-11 16:08 | 16:12 | 0.06 | 0.05 | Preempted after four minutes. A bug in the runner's cleanup turned "preempted" into "failed"; the loop ended and the controller powered itself off for 25 minutes. Fixed in a6d5c9d. |
| 1c | Restarted on the controller: data generation | slip-8b-1211-2136 | a6d5c9d | 12-11 16:37 | 17:05 | 0.47 | 0.43 | Preempted. |
| 1d | Data generation, resumed | slip-8b-1211-2207 | a6d5c9d | 12-11 17:07 | 18:35 | 1.46 | 1.31 | Preempted at 6,000 of 20,000 prompts written. |
| 1e | Data generation finished (20,000 prompts, 735 tokens/s); main head (depth 5, 1,247 updates, 3.8 h); head without unrolling (1.7 h); total-variation and KL fine-tunes (312 updates, 1.0 h each); start of the speed table | slip-8b-1211-2337 | a6d5c9d | 12-11 18:38 | 12-12 06:39 | 12.01 | 10.81 | Seven zones were out of stock before this VM started. Preempted during the speed table; finished cells were kept. |
| 1f | Speed table and ablation benchmarks finished (`e1.json`, `e2.json`); drift smoke test | slip-8b-1212-1141 | a6d5c9d | 12-12 06:42 | 11:54 | 5.22 | 4.69 | The smoke test failed as designed: 4 of 4 online updates did not fit in memory next to the 8B target, so the drift runs did not start. |
| 1g | The same smoke test, retried by the loop | slip-8b-1212-1656 | a6d5c9d | 12-12 11:57 | 12:15 | 0.32 | 0.28 | Stopped by hand: it would have failed the same way. The loop was stopped until the memory problem is fixed. |
| 2a | Drift, restarted with requests buffered on the CPU and caches sized per request | slip-8b-1212-1732 | a0e282b | 12-12 12:32 | 13:36 | 1.06 | 0.95 | The synthetic worst case fit (20.7 of 22.0 GB); the first real update did not. |
| 2b | The loop's retry of the same | slip-8b-1212-1838 | a0e282b | 12-12 13:38 | 14:06 | 0.46 | 0.41 | Stopped by hand. |
| 2c | A search over update settings (window 512 to 256 tokens, 128 to 32 rows) | slip-8b-1212-1908, slip-8b-1212-1940 | 75f001a, 320a064 | 12-12 14:09 | 15:20 | about 1.2 | about 1.1 | The first run ended on a syntax error in the script's own check. In the second, no setting fit: every real update ran out of memory from 15.2 GB in use, whatever its size. While restarting, the controller's disk filled with the runner's leftover tarballs and the copy of the head weights came out empty; they were restored from one of those tarballs and verified. The runner now deletes its tarballs. |
| 2d | A VM kept up to trace one real update step by step | slip-debug-1212 | 320a064 | 12-12 15:27 | 15:48 | 0.35 | 0.32 | Found it: the learner left the target trainable, so each update also computed a gradient for the target's output layer, which the head borrows: 1.2 GB that nobody used, needed twice during the backward pass. With the target frozen an update peaks 2 GB above its start instead of 6. The development runs had the same waste, so their update times (8 to 11% of decoding) are upper bounds; their other numbers are not affected, because that gradient was never applied. |
| 2e | Drift with the 8B target: settings search (512-token window, 128 rows fit), headline stream seed 0 (all three policies) and seed 1 (frozen, recent, start of replay) | slip-8b-1212-2046 | 54b47df | 12-12 15:46 | 12-13 03:48 | 12.02 | 10.82 | Ran to its 12-hour lifetime. A pass is about two hours and restarts from its beginning, so the replay pass of seed 1 was lost. |
| 2f | Seed 1, replay: four tries | slip-8b-1213-0850, -1035, -1316, -1437 | 54b47df | 12-13 03:50 | 10:01 | 6.07 | 5.46 | Each was preempted inside the pass (after 1.7, 2.7, 1.3 and 0.4 hours). Nothing usable came back from them. |
| 2g | Seed 1, replay, fifth try | slip-8b-1213-1503 | 54b47df | 12-13 10:03 | 12:44 | 2.66 | 2.40 | Preempted in the German phase. |
| 2h | Seed 1, replay (finished, `e4-german.json` complete); second stream, all three policies (`e4-planned.json`) | slip-8b-1213-1746 | 54b47df | 12-13 12:46 | 19:20 | 6.57 | 5.91 | Finished; the loop printed FINISHED and the controller powered itself off. |

Totals at the ledger's rate, which is an upper bound for spot: 69.2 GPU-hours on one L4 over all steps above
and the pre-flight before them, $62.3, of which 9.5 hours ($8.5) are estimates for two runs whose end was not
recorded. The Qwen3-8B steps (1a to 2h) are 49.9 of those hours. The controller, an e2-small, was up for about
51 hours, under $2. Not run: the online-distilled draft-model baseline, the batch-size experiment, and a head
without the fusion of three layers.

## Notes

**Dev drift, 60 requests per phase (step 0b).** Kept tokens per target pass, tree drafting, greedy:

| Stream | Policy | Per phase | Chat probe before and after each phase |
|---|---|---|---|
| chat, German, chat | frozen | 2.30, 1.26, 2.26 | 2.34 throughout |
| | recent | 2.25, 1.31, 2.14 | 2.34, 2.19, 2.18, 2.21 |
| | replay 0.3 | 2.27, 1.31, 2.18 | 2.34, 2.30, 2.23, 2.27 |
| chat, code, medical, chat | frozen | 2.30, 2.30, 1.84, 2.26 | 2.34 throughout |
| | recent | 2.24, 2.37, 1.89, 2.14 | 2.34, 2.22, 2.15, 2.15, 2.18 |
| | replay 0.3 | 2.26, 2.35, 1.90, 2.20 | 2.34, 2.29, 2.23, 2.25, 2.22 |

Learning helps a little on the new traffic (German 1.26 to 1.31, last third of the phase 1.31 to 1.39; code
steady state 2.37 to 2.53; medical 1.84 to 1.90) and costs a little on chat, already in the first phase, where
the traffic is the kind the head was trained on (2.30 to 2.25, probe 2.34 to 2.19). Replay recovers about half
of that loss. Updates cost 9 to 11% of decode time. One seed, so differences of a few hundredths are not
established.

Checked for a bug: `tests/test_online_matches_offline.py` runs one sequence through the learner's loss and
through the offline loss and they agree to 1e-3, so the learner optimises what offline training optimises.
What differs from offline training is the regime: 60 requests are about 8,000 tokens where the head was
trained on 4.5 million; the learning rate is constant at 5e-5 with a fresh Adam, where offline training ended
at zero; labels are the top 64 probabilities; batches are 4 sequences. Nothing was tuned after seeing these
numbers. Step 0c runs a 600-request German phase at the default learning rate and at a fifth of it, to see
whether more traffic or smaller steps change the picture, before the 8B drift runs are designed.

**Long German phase (steps 0c, 0d).** Kept tokens per pass on German, in blocks of 100 requests:

| Policy | Learning rate | German, by 100 requests | Chat phase after | Chat probe: start, after each phase |
|---|---|---|---|---|
| frozen | | 1.29, 1.31, 1.35, 1.31, 1.31, 1.28 | 2.27 | 2.34 throughout |
| recent | 5e-5 | 1.36, 1.47, 1.53, 1.52, 1.53, 1.51 | 2.07 | 2.34, 2.23, 2.16, 2.15 |
| replay 0.3 | 5e-5 | 1.35, 1.45, 1.51, 1.50, 1.52, 1.50 | 2.17 | 2.34, 2.28, 2.29, 2.26 |
| recent | 1e-5 | 1.33, 1.40, 1.46, 1.46, 1.46, 1.45 | 2.20 | 2.34, 2.34, 2.23, 2.30 |
| replay 0.3 | 1e-5 | not run (login expired) | | |

With enough traffic the picture is clear. A learning head gains about 16% on German (1.31 to about 1.52) and
gets there within 200 to 300 requests, then stops improving. It pays for this on chat: the probe falls from
2.34 to 2.15, and the chat phase after German runs at 2.07 where the frozen head keeps 2.27. Replay gives up
almost nothing on German (1.50) and keeps most of chat (probe 2.26, chat phase 2.17). A fifth of the learning
rate gains less (1.45) and forgets less (2.30, 2.20). This is the trade-off the write-up derives, measured.
One seed.

What it means for the 8B drift runs: 150 requests per phase would end before the head has adapted. The
shifted phase needs about 400 requests for the plateau to show.


**Drift with the 8B target (steps 2e to 2h).** Kept tokens per target pass, tree drafting, greedy. German
column: the last 200 of 400 German requests. Two seeds.

| Policy | Chat before | German | Chat after | Chat probe, start and end |
|---|---|---|---|---|
| frozen | 2.60, 2.63 | 1.30, 1.31 | 2.57, 2.57 | 2.66 and 2.66; 2.50 and 2.50 |
| recent | 2.47, 2.48 | 1.60, 1.59 | 2.32, 2.35 | 2.66 and 2.37; 2.50 and 2.30 |
| replay 0.3 | 2.47, 2.49 | 1.58, 1.58 | 2.42, 2.44 | 2.66 and 2.47; 2.50 and 2.36 |

Second stream, 150 requests per phase, one seed:

| Policy | Chat | Code | Medical | Chat |
|---|---|---|---|---|
| frozen | 2.60 | 2.75 | 2.32 | 2.58 |
| recent | 2.47 | 3.03 | 2.57 | 2.38 |
| replay 0.3 | 2.49 | 3.04 | 2.59 | 2.44 |

The German shift halves what the frozen head keeps. Learning wins back 0.3 tokens per pass and is still rising
after 400 requests (1.63 and 1.66 on the last 40). It costs 0.14 on the first chat phase and 0.24 on the chat
phase after German; replay returns 0.1 of the latter. On code and medical the learning head ends above the
frozen one, by 0.35 and 0.4 in the second half of each phase.

An update peaks at 20.7 GB of 22.0. Per pass over the German stream: decoding 5,600 s, collecting 40 s,
updates 1,080 to 1,110 s, replay target passes 46 s, so learning adds 19% (recent) and 21% (replay) to the
decoding time, and the whole stream takes 9 to 11% longer than with a frozen head. On the second stream the
same updates are 30 to 31% of a shorter decoding time and the stream takes 29% longer.
