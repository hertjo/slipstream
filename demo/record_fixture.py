"""Record one compared generation from a running server as the page's sample conversation.

    python -m demo.server --device mps --port 8756 &
    python -m demo.record_fixture --port 8756                  # writes demo/fixture.json

`/?demo=1` then shows that conversation without a model (`python -m demo.server --no-model`), and
`/?demo=1&trace=1` opens its trace (`&pass=12` or `&pass=miss` picks a pass, `&play=1` plays it). Pass
--drop-timings when the machine is busy: the text, the kept guesses and the pass counts do not depend on
load, the seconds do.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
SETTINGS = {"method": "head-tree", "temperature": 0.0, "max_new": 192, "depth": 5, "k": 4, "width": 8,
            "seed": 0, "compare": True}
TIMINGS = ("seconds", "tokens_per_s", "prefill_seconds")


def events(url: str, body: dict):
    """The server-sent events of one request, as (name, data) pairs."""
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    block = ""
    with urllib.request.urlopen(request, timeout=3600) as response:
        for raw in response:
            line = raw.decode()
            if line != "\n":
                block += line
                continue
            fields = dict(part.split(": ", 1) for part in block.strip().split("\n"))
            yield fields["event"], json.loads(fields["data"])
            block = ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8756)
    ap.add_argument("--group", type=int, default=0, help="example group: 0 coding, 1 medical, 2 math, 3 chat")
    ap.add_argument("--item", type=int, default=3)
    ap.add_argument("--drop-timings", action="store_true")
    a = ap.parse_args()

    base = f"http://127.0.0.1:{a.port}"
    config = json.load(urllib.request.urlopen(base + "/api/config"))
    groups = config["examples"]["groups"]
    example = groups[a.group]["items"][a.item]
    settings = {**SETTINGS, "head": config["heads"][0]}

    labels = {m["id"]: m["label"] for m in config["methods"]}
    runs = {name: {"id": name, "label": labels[name], "content": "", "pieces": [], "rounds": [], "stats": None,
                   "state": "done"} for name in ("plain", settings["method"])}
    reply = {"role": "assistant", "content": "", "runs": list(runs.values())}
    messages = [{"role": "user", "content": example["prompt"]}]
    for event, data in events(base + "/api/generate", {"messages": messages, "settings": settings}):
        if event == "round":
            run = runs[data["run"]]
            run["rounds"].append({"first": len(run["pieces"]), "count": len(data["pieces"]), "trace": data["trace"]})
            run["content"] += "".join(p["text"] for p in data["pieces"])
            run["pieces"] += data["pieces"]
        elif event == "stats":
            data.pop("text")
            runs[data["run"]]["stats"] = data
        elif event == "compare":
            reply["compare"] = data
        elif event in ("error", "busy"):
            raise SystemExit(data["message"])
    reply["content"] = reply["runs"][-1]["content"]

    if a.drop_timings:
        for run in reply["runs"]:
            for key in TIMINGS:
                run["stats"][key] = None
            for r in run["rounds"]:
                r["trace"]["ms"] = None
        reply["compare"]["speedup"] = None

    fixture = {
        "note": "Recorded from a real run with demo/record_fixture.py (Qwen3-0.6B, head trained on chat).",
        "model": {k: config[k] for k in ("target", "device", "dtype", "heads", "draft_model")},
        "title": example["title"],
        "settings": settings,
        "messages": messages + [reply],
        "other_titles": [groups[1]["items"][1]["title"], groups[2]["items"][0]["title"]],
    }
    # Written compactly: the trees of every pass make this a few thousand nodes.
    (HERE / "fixture.json").write_text(json.dumps(fixture, separators=(",", ":"), ensure_ascii=False))
    pieces = reply["runs"][-1]["pieces"]
    print(f"wrote demo/fixture.json: {len(pieces)} pieces, {sum(p['drafted'] for p in pieces)} from kept guesses, "
          f"{len(reply['runs'][-1]['rounds'])} passes")


if __name__ == "__main__":
    main()
