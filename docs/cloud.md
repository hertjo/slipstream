# Running on rented GPUs

Everything here works on one Google Cloud project, named by the `PROJECT` environment variable, with the
`gcloud` CLI logged in. The runs use spot VMs with one L4 (24 GB).

## One job

```sh
MAX_HOURS=6 cloud/run.sh bash scripts/experiments.sh
```

`cloud/run.sh` creates a spot VM, ships the checkout, starts the job detached, polls it once a minute,
pulls results every ten minutes and deletes the VM when the job ends. What it guarantees:

- **A budget.** Every VM is entered in a ledger (`runs/cloud-ledger.jsonl` of the main checkout) at the
  on-demand price, which spot never exceeds. No VM starts if its whole lifetime could take the total past
  `BUDGET_USD` (default 400). `cloud/status.sh` prints the instances and the total.
- **A lifetime.** Every VM gets `--max-run-duration` (`MAX_HOURS`) and deletes itself then, whatever
  happens to the machine that started it.
- **One GPU at a time.** It refuses to start while another instance exists.
- **An honest ending.** It exits with the job's own code, 2 if no zone had a GPU, 3 if the VM vanished
  first (preempted), 4 if
  results could not be downloaded, 6 if the cloud API stopped answering (for example an expired login; the
  VM may then still be running and is charged to its deadline).
- **Provenance.** The commit travels with the job and is written into every result file.

Jobs skip what is finished: data generation by chunk, training from its last checkpoint, benchmarks by
cell. So the answer to a preemption is to run the same command again, which `cloud/retry.sh` does:

```sh
MAX_HOURS=12 cloud/retry.sh bash scripts/experiments.sh
```

## A sequence that outlives the laptop

A login expires and a laptop closes. For a sequence of many hours, a small always-on VM drives the GPU
runs instead:

```sh
cloud/controller.sh create                               # an e2-small, about 2 cents an hour
cloud/controller.sh start bash scripts/experiments.sh    # ship this checkout, run cloud/retry.sh there in tmux
cloud/controller.sh status                               # the tail of its log, and its ledger
cloud/controller.sh fetch                                # bring results home, merge its ledger entries
cloud/controller.sh delete                               # when done; fetch first
```

- It authenticates as the project's default compute service account through the metadata server
  (`--scopes=cloud-platform`). No key is created and no IAM binding is changed. If that account may not
  create instances in your project, this will fail at the first GPU VM; grant it there or drive from the
  laptop.
- It has no GitHub credentials. Results stay on its disk until `fetch`; committing them happens on the
  laptop.
- Its budget counts what the laptop's ledger had spent when the job was started (`SPENT_ELSEWHERE`), and
  `fetch` merges its entries into the laptop's ledger. The controller itself is in the laptop's ledger.
- The one-GPU rule ignores the controller.
- When the job has finished, the controller stops itself. A stopped VM keeps its disk and costs a few cents
  a day. If the job could not be finished it stays up and its log ends with the reason.
  To remove it by hand: `gcloud compute instances delete slip-controller --zone us-central1-a --project $PROJECT`.

Handing a running sequence over from the laptop to the controller, at a step boundary:

1. Wait for a step to finish on the GPU VM (the job log says so) and let the next pull happen, or pull by
   hand.
2. Stop the laptop's `cloud/retry.sh`, then its `cloud/run.sh`; the runner deletes its VM on the way out.
3. Check `cloud/status.sh`: no instance but the controller.
4. `cloud/controller.sh start <the same job>`. It ships the pulled state, and the job continues with the
   next unfinished step.

At most ten minutes of work are repeated, and there are never two GPU VMs.
