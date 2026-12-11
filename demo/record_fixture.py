"""Record one compared generation from a running server as the page's sample conversation.

    python -m demo.server --device mps --port 8756 &
    python -m demo.record_fixture --port 8756                  # writes demo/fixture.json

`/?demo=1` then shows that conversation without a model (`python -m demo.server --no-model`). Pass
--drop-timings when the machine is busy: the text, the kept guesses and the pass counts do not depend on
load, the seconds do.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
SETTINGS = {"method": "head-tree", "temperature": 0.0, "max_new": 128, "depth": 5, "k": 4, "width": 8,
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

    reply = {"role": "assistant", "content": "", "pieces": [], "stats": []}
    messages = [{"role": "user", "content": example["prompt"]}]
    for event, data in events(base + "/api/generate", {"messages": messages, "settings": settings}):
        if event == "start":                        # the second run writes the answer again
            reply["content"], reply["pieces"] = "", []
        elif event == "round":
            reply["content"] += "".join(p["text"] for p in data["pieces"])
            reply["pieces"] += data["pieces"]
        elif event == "stats":
            data.pop("text")
            reply["stats"].append(data)
        elif event == "compare":
            reply["compare"] = data
        elif event in ("error", "busy"):
            raise SystemExit(data["message"])

    if a.drop_timings:
        for stats in reply["stats"]:
            for key in TIMINGS:
                stats[key] = None
        reply["compare"]["speedup"] = None

    fixture = {
        "model": {k: config[k] for k in ("target", "device", "dtype", "heads", "draft_model")},
        "title": example["title"],
        "settings": settings,
        "messages": messages + [reply],
        "other_titles": [groups[1]["items"][1]["title"], groups[2]["items"][0]["title"]],
    }
    (HERE / "fixture.json").write_text(json.dumps(fixture, indent=1, ensure_ascii=False))
    print(f"wrote demo/fixture.json: {len(reply['pieces'])} pieces, "
          f"{sum(p['drafted'] for p in reply['pieces'])} from kept guesses")


if __name__ == "__main__":
    main()
