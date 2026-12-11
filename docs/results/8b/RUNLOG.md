# Run log

One row of facts per step: when, on which VM, from which commit, how long, what it cost at the ledger's
rate ($0.90 per hour, an upper bound for spot), and what went wrong. Times are local (US Eastern).

| # | Step | VM | Commit | Start | End | Hours | Dollars | Notes |
|---|---|---|---|---|---|---|---|---|
| 0a | GPU tests and dev drift, first try | slip-dev-1211-0014 | ba93858 | 12-11 00:14 | 00:35 | 0.34 | 0.31 | Preempted during the tests; nothing usable came back. Added `cloud/retry.sh`. |
| 0b | GPU tests (46 passed) and dev drift on Qwen3-0.6B, both streams, 60 requests per phase | slip-dev-1211-0035 | 3067224 | 12-11 00:35 | 03:00 | 2.40 | 2.16 | Finished. Results in `docs/results/dev/`. See the note below. |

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
