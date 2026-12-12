"""A local chat window for trying the decoder by hand.

    python -m demo.server --device mps --port 8756        # then open http://127.0.0.1:8756

One page, served from this file's directory, and three endpoints. Generation streams back as server-sent
events, one per target pass, so the page can show which tokens the draft wrote and which the target added.
Standard library only on the server side.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import torch

from slipstream.bench.run import load_head
from slipstream.decode import Round, generate
from slipstream.drafters import DraftModel, HeadDrafter
from slipstream.model import Qwen3

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"                           # third-party files the page loads (the math renderer)
VENDOR_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".woff2": "font/woff2"}
METHODS = ["plain", "head-chain", "head-tree", "model-chain", "model-tree"]
LABELS = {"plain": "plain", "head-chain": "draft head, chain", "head-tree": "draft head, tree",
          "model-chain": "draft model, chain", "model-tree": "draft model, tree"}
DEFAULTS = {"method": "head-tree", "temperature": 0.0, "max_new": 256, "depth": 5, "k": 4, "width": 8,
            "seed": 0, "compare": False}

# Example prompts come from held-out splits only (HumanEval, MedQA test, GSM8K test, UltraChat test), so
# nothing here was seen when a head was trained. Their licences are on the dataset cards; the file keeps
# a few prompts each and names its sources.
EXAMPLE_GROUPS = [("Coding", "code"), ("Medical", "medical"), ("Math", "math"), ("Chat", "chat")]
SOURCES = {"code": "openai/openai_humaneval", "medical": "GBaker/MedQA-USMLE-4-options",
           "math": "openai/gsm8k", "chat": "HuggingFaceH4/ultrachat_200k"}


def example_title(domain: str, prompt: str) -> str:
    """A short label for the sidebar: the function name for code, the opening words otherwise."""
    if domain == "code":
        names = re.findall(r"def (\w+)\(", prompt)
        if names:
            return names[-1]                       # helpers come first in HumanEval; the task is last
    words = " ".join(prompt.split())
    return words if len(words) <= 46 else words[:45].rsplit(" ", 1)[0] + " …"


def load_examples(n: int = 8) -> dict:
    """The cached examples, built from the datasets on first start."""
    path = HERE / "examples.json"
    if path.exists():
        return json.loads(path.read_text())
    from slipstream.train.data import prompts
    groups = []
    for title, domain in EXAMPLE_GROUPS:
        items = [{"title": example_title(domain, p), "prompt": p} for p in prompts(domain, "test", n)]
        groups.append({"title": title, "source": SOURCES[domain], "items": items})
    data = {"groups": groups}
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    return data


class Engine:
    """The loaded models, and one generation at a time."""

    def __init__(self, target_id: str, device: str, runs: Path, draft_id: str | None, tokenizer_id: str):
        from transformers import AutoTokenizer
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.target_id, self.draft_id, self.runs = target_id, draft_id, runs
        self.tok = AutoTokenizer.from_pretrained(tokenizer_id, token=False)
        self.target = Qwen3.load(target_id, dtype=self.dtype, device=self.device)
        self.stop_ids = {self.tok.convert_tokens_to_ids(t) for t in ["<|im_end|>", "<|endoftext|>"]}
        self.heads: dict[str, object] = {}
        self.draft_model: Qwen3 | None = None
        self.busy = threading.Lock()
        self.halt = threading.Event()

    def head_names(self) -> list[str]:
        if not self.runs.is_dir():
            return []
        found = [p for p in self.runs.glob("*/head.safetensors") if (p.parent / "train.json").exists()]
        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)      # newest weights first: the default
        return [p.parent.name for p in found]

    def drafter(self, s: dict, rows: int):
        """A fresh drafter for one request, with a cache of `rows` rows. Heads and the draft model load
        on first use."""
        method = s["method"]
        if method == "plain":
            return None
        shape = dict(depth=s["depth"], max_len=rows)
        if method.endswith("tree"):
            shape.update(k=s["k"], width=s["width"])
        if method.startswith("head"):
            name = s.get("head") or (self.head_names() or [None])[0]
            if name is None or name not in self.head_names():
                raise ValueError(f"no trained head named {name!r} in {self.runs}")
            if name not in self.heads:
                self.heads[name] = load_head(self.target, self.runs / name)
            return HeadDrafter(self.heads[name], **shape)
        if self.draft_id is None:
            raise ValueError("the server was started without a draft model")
        if self.draft_model is None:
            self.draft_model = Qwen3.load(self.draft_id, dtype=self.dtype, device=self.device)
        return DraftModel(self.draft_model, **shape)

    def prompt_ids(self, messages: list[dict]) -> torch.Tensor:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        return torch.tensor(self.tok(text).input_ids, device=self.device)

    def trace(self, r: Round, draft_passes: int) -> dict:
        """One round for the page's trace view: the whole proposal, the kept path, and what the target wrote.

        A node is {t: its token as text, p: parent, d: depth, q: the draft's probability of the token after
        its parent, c: that of the whole path from the root}. The walk stopped at `path[-1]`; if that node
        has children, the draft guessed there and every guess was wrong.
        """
        tree = r.tree
        texts = [self.tok.decode([t]) for t in tree.ids]
        depths = [0] if tree.depth is None else tree.depth.tolist()     # plain decoding: the root alone
        nodes = []
        for i, (text, parent, depth) in enumerate(zip(texts, tree.parents, depths)):
            node = {"t": text, "p": parent, "d": depth}
            if tree.score is not None and parent >= 0:
                node["q"] = round(math.exp(tree.score[i] - tree.score[parent]), 4)
                node["c"] = round(math.exp(tree.score[i]), 4)
            nodes.append(node)
        return {"nodes": nodes, "path": r.path, "token": self.tok.decode([r.token]),
                "kept": sum(r.drafted), "written": len(r.tokens),      # written < path: the reply ended mid-round
                "missed": bool(tree.children[r.path[-1]]), "draft_passes": draft_passes,
                "ms": round(1000 * r.seconds, 1)}

    def run(self, ids: torch.Tensor, s: dict, method: str, emit) -> dict:
        """Decode once with `method`, emitting a `round` event per target pass. Returns the stats."""
        # Caches are sized for this request: the prompt, the reply, and one round of pending draft rows.
        rows = len(ids) + int(s["max_new"]) + s["depth"] * s["width"] + 16
        drafter = self.drafter({**s, "method": method}, rows)
        gen = torch.Generator(device=self.device).manual_seed(int(s["seed"]))
        out_ids: list[int] = []
        shown = ""

        draft_passes = 0

        def on_round(r: Round) -> bool:
            nonlocal shown, draft_passes
            pieces = []
            for token, was_draft in zip(r.tokens, r.drafted):
                out_ids.append(token)
                # Decode the whole reply and send what is new: a character split over several tokens
                # (or a merge of two) then arrives whole, with the token that completed it.
                text = self.tok.decode(out_ids, skip_special_tokens=True)
                if text.endswith("�"):
                    continue
                pieces.append({"text": text[len(shown):], "drafted": was_draft})
                shown = text
            spent = (drafter.passes if drafter is not None else 0) - draft_passes
            draft_passes += spent
            emit("round", {"run": method, "pieces": pieces, "trace": self.trace(r, spent)})
            return self.halt.is_set()

        started = time.perf_counter()
        result = generate(self.target, ids, int(s["max_new"]), float(s["temperature"]), drafter, "match",
                          self.stop_ids, gen, max_len=rows, on_round=on_round)
        wall = time.perf_counter() - started
        tokens = len(result.tokens)
        return {"run": method, "label": LABELS[method], "text": shown, "tokens": tokens,
                "passes": len(result.accepted), "tau": result.tau, "seconds": result.seconds,
                "tokens_per_s": tokens / result.seconds if result.seconds > 0 else 0.0,
                "prefill_seconds": max(wall - result.seconds, 0.0),      # reading the prompt, not timed above
                "prompt_tokens": len(ids), "stopped": self.halt.is_set()}


def clean_settings(raw: dict) -> dict:
    """Settings from the page, clamped to what the engine accepts."""
    s = {**DEFAULTS, **{k: v for k, v in raw.items() if k in DEFAULTS or k == "head"}}
    if s["method"] not in METHODS:
        raise ValueError(f"unknown method {s['method']!r}")
    s["temperature"] = min(max(float(s["temperature"]), 0.0), 1.5)
    s["max_new"] = min(max(int(s["max_new"]), 1), 1024)
    s["depth"] = min(max(int(s["depth"]), 1), 8)
    s["k"] = min(max(int(s["k"]), 1), 8)
    s["width"] = min(max(int(s["width"]), 1), 16)
    s["seed"] = int(s["seed"])
    return s


class Handler(BaseHTTPRequestHandler):
    engine: Engine | None
    examples: dict

    def log_message(self, *args):                  # the page polls nothing, so the default log is noise
        pass

    def send_json(self, data, status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, name: str, kind: str, cache: str = "no-store") -> None:
        body = (HERE / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def send_vendored(self, path: str) -> None:
        """A file under demo/vendor/, and nothing else: known types only, and no path that leaves the folder."""
        file = (HERE / path.lstrip("/")).resolve()
        if VENDOR not in file.parents or not file.is_file() or file.suffix not in VENDOR_TYPES:
            return self.send_json({"error": "not found"}, 404)
        # Vendored files change only with a new copy of the library, so the browser may keep them for a day.
        self.send_file(str(file.relative_to(HERE)), VENDOR_TYPES[file.suffix], "public, max-age=86400")

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/":
            self.send_file("index.html", "text/html; charset=utf-8")
        elif path.startswith("/vendor/"):
            self.send_vendored(path)
        elif path == "/api/fixture":
            # ?name=math picks fixture-math.json; the name is letters only, so it cannot point anywhere else.
            name = parse_qs(query).get("name", [""])[0]
            file = f"fixture-{name}.json" if name.isalpha() and (HERE / f"fixture-{name}.json").is_file() else "fixture.json"
            self.send_file(file, "application/json")
        elif path == "/api/config":
            e = self.engine
            if e is None:                          # --no-model: the page shows the recorded conversation
                model = json.loads((HERE / "fixture.json").read_text())["model"]
            else:
                model = {"target": e.target_id, "device": e.device.type, "dtype": str(e.dtype).split(".")[-1],
                         "heads": e.head_names(), "draft_model": e.draft_id}
            self.send_json({**model, "methods": [{"id": m, "label": LABELS[m]} for m in METHODS],
                            "defaults": DEFAULTS, "examples": self.examples})
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path not in ("/api/stop", "/api/generate") or self.engine is None:
            return self.send_json({"error": "not found"}, 404)
        if self.path == "/api/stop":
            self.engine.halt.set()
            return self.send_json({"ok": True})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()                         # HTTP/1.0: the stream ends when the connection closes

        def emit(event: str, data: dict) -> None:
            try:
                self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())
                self.wfile.flush()
            except OSError:                        # the page went away: stop decoding for nobody
                self.engine.halt.set()

        e = self.engine
        if not e.busy.acquire(blocking=False):
            return emit("busy", {"message": "Another generation is running. Stop it or wait for it to finish."})
        try:
            e.halt.clear()
            s = clean_settings(body.get("settings", {}))
            ids = e.prompt_ids(body["messages"])
            runs = ["plain", s["method"]] if s["compare"] and s["method"] != "plain" else [s["method"]]
            stats = []
            for i, method in enumerate(runs):
                emit("start", {"run": method, "label": LABELS[method], "index": i, "of": len(runs)})
                stats.append(e.run(ids, s, method, emit))
                emit("stats", stats[-1])
                if e.halt.is_set():
                    break
            if len(stats) == 2:
                plain, other = stats
                speedup = other["tokens_per_s"] / plain["tokens_per_s"] if plain["tokens_per_s"] else 0.0
                emit("compare", {"identical": plain["text"] == other["text"], "greedy": s["temperature"] == 0,
                                 "speedup": speedup})
            emit("done", {})
        except Exception as err:                   # shown in the page; the server keeps running
            emit("error", {"message": f"{type(err).__name__}: {err}"})
        finally:
            e.busy.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--tokenizer", default=None, help="defaults to the target's")
    ap.add_argument("--draft-model", default="Qwen/Qwen3-0.6B-Base", help="'none' to leave it out")
    ap.add_argument("--runs", type=Path, default=Path(__file__).resolve().parents[1] / "runs",
                    help="directory of trained heads (each with head.safetensors and train.json)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--port", type=int, default=8756)
    ap.add_argument("--no-model", action="store_true", help="serve the page and its recorded conversation only")
    a = ap.parse_args()

    Handler.examples = load_examples()
    Handler.engine = None
    if not a.no_model:
        print(f"loading {a.target} on {a.device} …", flush=True)
        draft = None if a.draft_model == "none" else a.draft_model
        Handler.engine = Engine(a.target, a.device, a.runs, draft, a.tokenizer or a.target)
        print(f"heads: {', '.join(Handler.engine.head_names()) or 'none found in ' + str(a.runs)}")
    print(f"open http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
