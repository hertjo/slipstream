# Run log

One row of facts per step: when, on which VM, from which commit, how long, what it cost at the ledger's
rate ($0.90 per hour, an upper bound for spot), and what went wrong. Times are local (US Eastern).

| # | Step | VM | Commit | Start | End | Hours | Dollars | Notes |
|---|---|---|---|---|---|---|---|---|
| 0a | GPU tests and dev drift, first try | slip-dev-1211-0014 | ba93858 | 12-11 00:14 | 00:35 | 0.34 | 0.31 | Preempted during the tests; nothing usable came back. Added `cloud/retry.sh`. |
| 0b | GPU tests (46 passed) and dev drift on Qwen3-0.6B, both streams, 60 requests per phase | slip-dev-1211-0035 | 3067224 | 12-11 00:35 | 03:00 | 2.40 | 2.16 | Finished. Results in `docs/results/dev/`. See the note below. |
| 0c | Long German phase (40, 600, 40 requests), Qwen3-0.6B, default learning rate: all three policies | slip-long-1211-0302 | 14330cd | 12-11 03:02 | 06:35 | 3.56 | 3.20 | Preempted after the three policies were done; `e4-german-long.json` is complete. |
| 0d | The same at a fifth of the learning rate, recent and replay | slip-long-1211-0637 | 14330cd | 12-11 06:38 | 12:38 | 6.00 | 5.40 | The gcloud login expired at 08:02 while the VM ran. `recent` came back; `replay` did not. The runner took the failed API call for a vanished VM; it now tells the two apart (exit 6). The VM ran to its 6 h lifetime and deleted itself at 12:38; `replay` was not rerun. The login was renewed at about 15:50 and the run continued. || 1a | 8B sequence started from the laptop | slip-8b-1211-1556 | 6280278 | 12-11 15:56 | 16:07 | 0.18 | 0.16 | Stopped on purpose during set-up, before any data existed, to hand the sequence to the controller. |
| | Controller created (e2-small, on demand; drives the runs from now on) | slip-controller | | 12-11 15:58 | | | 0.03 per hour | Uses the project's default service account; no keys, no IAM change. See `docs/cloud.md`. |
| 1b | 8B sequence (`scripts/sequence_8b.sh`), driven by the controller | slip-8b-1211-2108 and its successors | f7a589f | 12-11 16:08 (controller clock: 21:08 UTC) | | | | Drift design fixed beforehand: German phase of 400 requests, 2 seeds; second stream 150 requests per phase, 1 seed. |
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
