"""What the cloud runs have cost, and whether another one still fits the budget.

    cloud/ledger.py total                           # dollars spent so far
    cloud/ledger.py check  <machine> <max_hours>    # exit 1 if a new VM could pass the budget
    cloud/ledger.py start  <name> <machine> <zone> <max_hours>
    cloud/ledger.py end    <name>
    cloud/ledger.py spent                           # the total as a bare number
    cloud/ledger.py merge  <other ledger file>      # take over events recorded elsewhere

The ledger is one json line per event in runs/cloud-ledger.jsonl of the main checkout, so every worktree
counts against the same budget. A run that never logged its end (a crash of the local runner) is charged
its full maximum lifetime: the VM deletes itself then at the latest.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BUDGET_USD = float(os.environ.get("BUDGET_USD", 400))

# Dollars per hour, charged at the ON-DEMAND rate plus the boot disk. Spot prices move and the public
# calculators disagree ($0.40 to $0.71 for g2-standard-8, read 2026-12-10), but spot never costs more than
# on demand, so this over-counts and the cap holds. On-demand g2-standard-8 in us-central1: $0.8536/h
# (calculator.holori.com/gcp/vm/g2-standard-8/us-central1, updated 2026-07-16); 150 GB balanced disk: ~$0.02/h.
PRICE = {"g2-standard-8": 0.90, "g2-standard-12": 1.05, "g2-standard-16": 1.20,
         "e2-small": 0.03, "e2-medium": 0.05}      # the controller, on demand, with its disk

# Spending recorded in another ledger (the laptop's, when this one is the controller's).
SPENT_ELSEWHERE = float(os.environ.get("SPENT_ELSEWHERE", 0))


def ledger_path() -> Path:
    if "LEDGER" in os.environ:
        return Path(os.environ["LEDGER"])
    here = Path(__file__).resolve().parent
    common = subprocess.run(["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            capture_output=True, text=True, check=True).stdout.strip()
    return Path(common).parent / "runs" / "cloud-ledger.jsonl"       # <main checkout>/runs/


def events() -> list[dict]:
    path = ledger_path()
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def runs() -> list[dict]:
    """One record per VM, with its cost so far."""
    by_name: dict[str, dict] = {}
    for e in events():
        by_name.setdefault(e["name"], {}).update(e)
    now = time.time()
    out = []
    for r in by_name.values():
        deadline = r["start"] + 3600 * r["max_hours"]
        end = r.get("end") or (deadline if now > deadline else now)       # unfinished: still running, or lost
        r["hours"] = (end - r["start"]) / 3600
        r["cost"] = r["hours"] * r["usd_per_hour"]
        r["state"] = "done" if "end" in r else ("lost" if now > deadline else "running")
        out.append(r)
    return out


def total() -> float:
    return SPENT_ELSEWHERE + sum(r["cost"] for r in runs())


def merge(other: Path) -> int:
    """Add the events of another ledger file that this one does not have yet. Returns how many."""
    have = {json.dumps(e, sort_keys=True) for e in events()}
    new = [e for e in map(json.loads, other.read_text().splitlines()) if json.dumps(e, sort_keys=True) not in have]
    for e in new:
        append(e)
    return len(new)


def append(event: dict) -> None:
    path = ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(event) + "\n")


def main() -> None:
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "total":
        for r in runs():
            when = time.strftime("%m-%d %H:%M", time.localtime(r["start"]))
            note = "  (estimated)" if r.get("estimated") else ""
            print(f"  {when}  {r['name']:26s} {r['machine']:14s} {r['hours']:5.2f} h  ${r['cost']:6.2f}  {r['state']}{note}")
        print(f"spent ${total():.2f} of ${BUDGET_USD:.0f}")
    elif cmd == "spent":
        print(f"{total():.2f}")
    elif cmd == "merge":
        print(f"{merge(Path(args[0]))} ledger events added")
    elif cmd == "check":
        machine, max_hours = args[0], float(args[1])
        if machine not in PRICE:
            sys.exit(f"no price for {machine} in cloud/ledger.py; add it before launching")
        worst = total() + PRICE[machine] * max_hours
        if worst > BUDGET_USD:
            sys.exit(f"refusing: ${total():.2f} spent, this run could add ${PRICE[machine] * max_hours:.2f}, "
                     f"budget is ${BUDGET_USD:.0f}")
        print(f"budget ok: ${total():.2f} spent, this run adds at most ${PRICE[machine] * max_hours:.2f}")
    elif cmd == "start":
        name, machine, zone, max_hours = args[0], args[1], args[2], float(args[3])
        append({"name": name, "machine": machine, "zone": zone, "start": time.time(), "max_hours": max_hours,
                "usd_per_hour": PRICE[machine]})
    elif cmd == "end":
        append({"name": args[0], "end": time.time()})
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
