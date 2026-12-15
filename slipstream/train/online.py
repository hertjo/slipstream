"""Train the draft head on the traffic it serves, from what verification computes anyway.

Every verification pass gives the target's tapped hidden states and its next-token distribution at every
node of the draft tree. Along the kept path these are exactly what offline training reads from a target
pass, so a served request becomes a training sequence at no extra target cost. Rejected children of kept
nodes add "what if the draft had been right here" rows: the same context with another next token.

Three policies decide what an update sees:

    frozen   nothing is collected, the head never changes
    recent   the last `buffer_requests` served requests
    replay   the same, with each sample replaced by one from the original training file at rate λ

Replay needs a target pass per replayed sequence. That is the one thing here that is not free, and its
time is reported on its own.
"""
from __future__ import annotations

import gc
import json
import random
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..decode import sync
from ..head import Head
from ..model import Output
from ..tree import Tree

POLICIES = ("frozen", "recent", "replay")


@dataclass
class Episode:
    """One sequence as the head trains on it. Position j holds what the target computed after token j."""
    tokens: list[int]                                  # t_0 .. t_L: one more than the positions below
    taps: list[torch.Tensor] = field(default_factory=list)        # per position, the raw tapped states [C]
    label_ids: list[torch.Tensor] = field(default_factory=list)   # per position, top-K token ids [K]
    label_probs: list[torch.Tensor] = field(default_factory=list)  # and their probabilities [K]
    labelled: list[bool] = field(default_factory=list)            # prompt positions carry no label
    # Rejected children of kept nodes: (position of the parent, the child's token, its label ids and probs).
    siblings: list[tuple[int, int, torch.Tensor, torch.Tensor]] = field(default_factory=list)

    def to(self, device) -> "Episode":
        """A copy with its tensors on `device`."""
        def move(tensors):
            return [t.to(device) for t in tensors]
        return Episode(self.tokens, move(self.taps), move(self.label_ids), move(self.label_probs), self.labelled,
                       [(pos, tok, ids.to(device), probs.to(device)) for pos, tok, ids, probs in self.siblings])


def raw_taps(head: Head, out: Output) -> torch.Tensor:
    """What `Head.features` fuses, before the fuse layer: [T, C]. Stored raw so that fuse keeps training."""
    return (torch.cat(out.taps, -1) if head.config.fused else out.hidden)[0]


def top_k_label(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The k most likely tokens of the target and their probabilities (temperature 1). logits: [N, V]."""
    probs, ids = torch.softmax(logits.float(), -1).topk(k, dim=-1)
    return ids, probs


def coarse_divergence(head_logits: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor, loss: str):
    """Loss between a top-K label and the head's distribution, per row. head_logits: [N, V]; ids, probs: [N, K].

    Only K probabilities of the target are stored, so both distributions are compared on K + 1 outcomes:
    the K stored tokens and "any other token", which carries the target's remaining mass 1 - sum(probs)
    and the head's remaining mass. For KL this is a lower bound on the divergence over the full vocabulary
    (merging outcomes can only lose divergence), and it is tight when the head spreads its remaining mass
    like the target does.
    """
    logq = torch.log_softmax(head_logits.float(), -1).gather(-1, ids)                # [N, K]
    p_rest = (1 - probs.sum(-1)).clamp_min(1e-8)
    q_rest = (1 - logq.exp().sum(-1)).clamp_min(1e-8)
    if loss == "kl":
        kept = (probs * (probs.clamp_min(1e-8).log() - logq)).sum(-1)
        return kept + p_rest * (p_rest.log() - q_rest.log())
    if loss == "tv":
        return 0.5 * ((probs - logq.exp()).abs().sum(-1) + (p_rest - q_rest).abs())
    raise ValueError(loss)


class OnlineLearner:
    def __init__(self, head: Head, policy: str = "recent", buffer_requests: int = 32, replay_rate: float = 0.3,
                 replay_path: Path | None = None, top_k: int = 64, steps: int = 3, decay: float = 0.8,
                 loss: str = "kl", lr: float = 5e-5, update_every: int = 4, updates: int = 4, batch: int = 4,
                 max_len: int = 640, seed: int = 0, positions: int | None = 128, replay_pool: int = 256):
        assert policy in POLICIES
        assert policy != "replay" or replay_path is not None, "replay needs the original training file"
        self.head, self.policy = head.float(), policy          # the head learns in fp32 whatever the target runs in
        # The head borrows the target's output layer. Left trainable, that layer would get a gradient of its
        # own in every update: never applied (the optimizer holds the head only), but a vocabulary-sized
        # tensor, more than a gigabyte for a large target, and the backward pass needs room for it twice.
        head.target.requires_grad_(False)
        self.top_k, self.steps, self.decay, self.loss = top_k, steps, decay, loss
        self.replay_rate, self.update_every, self.updates, self.batch = replay_rate, update_every, updates, batch
        self.max_len = max_len
        # As in offline training: each unroll step's loss is a mean over this many uniformly drawn rows, an
        # unbiased estimate that keeps the vocabulary-sized tensors small enough for a large target.
        self.positions = positions
        self.draws = torch.Generator().manual_seed(seed)
        self.buffer: deque[Episode] = deque(maxlen=buffer_requests)
        self.episode: Episode | None = None
        self.requests = 0
        self.rng = random.Random(seed)
        self.opt = torch.optim.AdamW(head.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
        # Replay draws from a fixed pool of training sequences. Each one needs a target pass for its features
        # and labels; that pass is made once, the first time the sequence is drawn, and kept on the CPU.
        lines = Path(replay_path).read_text().splitlines() if policy == "replay" else []
        self.replay_lines = random.Random(seed).sample(lines, min(replay_pool, len(lines)))
        self.replay_cache: dict[int, Episode] = {}
        # Where the time goes: collecting labels during decoding, gradient steps, target passes for replay.
        self.seconds = {"collect": 0.0, "update": 0.0, "replay_target": 0.0}
        self.losses: list[float] = []
        self.skipped_out_of_memory = 0                 # updates given up because they did not fit on the card
        self.update_events = 0                         # calls of update() that had something to learn from
        self.peak_update_gb = 0.0                      # most GPU memory in use during any update
        self.longest_episode = 0                       # positions of the longest request kept, before cutting
        self.base_update_gb = 0.0                      # most GPU memory already in use when an update began
        self.out_of_memory_note = ""                   # where the first update that did not fit stood

    @property
    def learning(self) -> bool:
        return self.policy != "frozen"

    # ------------------------------------------------------------------ collecting, during decoding
    @torch.no_grad()
    def begin(self, prompt: torch.Tensor, prefill: Output) -> None:
        """A request starts: the target's pass over the prompt gives the first positions, without labels."""
        if not self.learning:
            return
        self.end_request()                                     # a request the caller never closed
        t0 = time.perf_counter()
        taps = raw_taps(self.head, prefill)
        self.episode = Episode(tokens=prompt.tolist(), taps=list(taps), labelled=[False] * len(taps))
        blank = torch.zeros(self.top_k, device=taps.device)
        self.episode.label_ids = [blank.long()] * len(taps)
        self.episode.label_probs = [blank] * len(taps)
        self.seconds["collect"] += time.perf_counter() - t0

    @torch.no_grad()
    def observe(self, path: list[int], tree: Tree, target: Output, token: int) -> None:
        """One verification pass: positions along the kept path, and the rejected children of kept nodes."""
        if not self.learning or self.episode is None:
            return
        t0 = time.perf_counter()
        ep = self.episode
        taps = raw_taps(self.head, target)
        first = len(ep.taps)                                   # the position of the round's root
        on_path = {node: first + i for i, node in enumerate(path)}
        rejected = [node for node, parent in enumerate(tree.parents) if node not in on_path and parent in on_path]
        # Labels only for the nodes that are stored: the kept path and the rejected children of its nodes.
        # A softmax over the vocabulary for every node of the tree would be most of the collecting time.
        wanted = torch.tensor(path + rejected, device=taps.device)
        ids, probs = top_k_label(target.logits[0, wanted], self.top_k)
        kept = taps[wanted[: len(path)]]                       # a copy: a view would keep every node's states alive
        for i in range(len(path)):
            ep.taps.append(kept[i])
            ep.label_ids.append(ids[i])
            ep.label_probs.append(probs[i])
            ep.labelled.append(True)
        ep.tokens += [tree.ids[node] for node in path[1:]] + [token]
        for j, node in enumerate(rejected, start=len(path)):
            ep.siblings.append((on_path[tree.parents[node]], tree.ids[node], ids[j], probs[j]))
        self.seconds["collect"] += time.perf_counter() - t0

    def end_request(self) -> None:
        """The request is over: keep it, and update the head when it is time."""
        if self.episode is None:
            return
        if len(self.episode.taps) > self.steps + 1:
            # Kept on the CPU: next to a large target every megabyte on the card is needed for the update
            # itself, and an episode is only read when an update draws it.
            self.longest_episode = max(self.longest_episode, len(self.episode.taps))
            self.buffer.append(self.episode.to("cpu"))
        self.episode = None
        self.requests += 1
        if self.requests % self.update_every == 0:
            self.update()

    # ------------------------------------------------------------------ learning, between requests
    def episode_loss(self, ep: Episode) -> torch.Tensor:
        """The offline training loss on one episode: unrolled `steps` deep, plus the rejected-children rows."""
        head, dev = self.head, self.head.fc.weight.device
        # A long request is cut to its last max_len positions: the labels are at the end, after the prompt.
        first = max(len(ep.taps) - self.max_len, 0)
        L = len(ep.taps) - first
        tokens = torch.tensor(ep.tokens[first: first + L + 1], device=dev)
        g = head.fuse(torch.stack(ep.taps[first:]).float())                          # [L, H]
        label_ids, label_probs = torch.stack(ep.label_ids[first:]), torch.stack(ep.label_probs[first:]).float()
        labelled = torch.tensor(ep.labelled[first:], device=dev)

        keys, values, feat, total, weight = [], [], g, 0.0, 0.0
        for s in range(1, self.steps + 1):
            # Step s at anchor a is the pair (feature after a + s - 1 tokens of drafting, token a + s) and
            # predicts position a + s, so anchors stop at L - s - 1.
            n = L - s
            x = head.pair_inputs(feat[:n], tokens[s:s + n])[None]
            positions = first + torch.arange(s - 1, s - 1 + n, device=dev)[None]
            # Step 1 rows see earlier step 1 rows; a deeper row also sees its own anchor's earlier steps.
            blocks = [torch.ones(n, L - 1, dtype=torch.bool, device=dev).tril()]
            blocks += [torch.eye(n, L - j, dtype=torch.bool, device=dev) for j in range(2, s + 1)]
            out, k, v = head.rows(x, positions, keys, values, torch.cat(blocks, 1))
            keys.append(k)
            values.append(v)
            feat = out[0]
            rows = labelled[s:s + n].nonzero()[:, 0]                                 # anchors whose label exists
            if self.positions is not None and len(rows) > self.positions:
                rows = rows[torch.randperm(len(rows), generator=self.draws)[: self.positions].to(dev)]
            if len(rows):
                step_loss = coarse_divergence(head.logits(feat[rows]), label_ids[rows + s], label_probs[rows + s],
                                              self.loss)
                if s == 1:
                    step_loss = torch.cat([step_loss, self.sibling_loss(ep, g, first, keys[0], values[0])])
                total = total + self.decay ** (s - 1) * step_loss.mean()
                weight += self.decay ** (s - 1)
        return total / weight if weight else None      # None: nothing in this window carries a label

    def sibling_loss(self, ep: Episode, g: torch.Tensor, first: int, keys: torch.Tensor, values: torch.Tensor):
        """Rejected children: the pair (feature at the parent, the child's token) in place of the true pair.

        Such a row sees the true rows before its parent and itself, which is what the head saw when it
        proposed that child as a first-level guess.
        """
        dev, L = g.device, len(g)
        sibs = [s for s in ep.siblings if 1 <= s[0] - first < L - 1]                  # parents inside the window
        if self.positions is not None and len(sibs) > self.positions:
            sibs = [sibs[i] for i in torch.randperm(len(sibs), generator=self.draws)[: self.positions].tolist()]
        if not sibs:
            return torch.zeros(0, device=dev)
        anchors = torch.tensor([s[0] - first for s in sibs], device=dev)
        x = self.head.pair_inputs(g[anchors], torch.tensor([s[1] for s in sibs], device=dev))[None]
        before = torch.arange(L - 1, device=dev)[None] < anchors[:, None]            # true rows before the parent
        mask = torch.cat([before, torch.eye(len(sibs), dtype=torch.bool, device=dev)], 1)
        out, _, _ = self.head.rows(x, first + anchors[None], [keys], [values], mask)
        ids, probs = torch.stack([s[2] for s in sibs]), torch.stack([s[3] for s in sibs]).float()
        return coarse_divergence(self.head.logits(out[0]), ids, probs, self.loss)

    @torch.no_grad()
    def replay_episode(self) -> Episode:
        """A sequence of the original training data, with features and labels from a fresh target pass."""
        target, dev = self.head.target, self.head.fc.weight.device
        index = self.rng.randrange(len(self.replay_lines))
        if index in self.replay_cache:
            return self.replay_cache[index].to(dev)
        t0 = time.perf_counter()
        row = json.loads(self.replay_lines[index])
        ids = (row["prompt"] + row["response"])[: self.max_len + len(row["prompt"])]   # keep some response
        out = target(torch.tensor([ids[:-1]], device=dev), target.new_cache(1, len(ids)))
        label_ids, label_probs = top_k_label(out.logits[0], self.top_k)
        first_label = len(row["prompt"]) - 1                    # from here on the next token is a response token
        ep = Episode(tokens=ids, taps=list(raw_taps(self.head, out)), label_ids=list(label_ids),
                     label_probs=list(label_probs), labelled=[j >= first_label for j in range(len(ids) - 1)])
        sync(dev)
        self.seconds["replay_target"] += time.perf_counter() - t0
        self.replay_cache[index] = ep.to("cpu")
        return ep

    def update(self) -> None:
        """`updates` gradient steps, each on `batch` episodes drawn by the policy."""
        if not self.learning or not self.buffer:
            return
        dev = self.head.fc.weight.device
        sync(dev)
        t0 = time.perf_counter()
        self.update_events += 1
        on_gpu = dev.type == "cuda"
        if on_gpu:
            # Decoding leaves its freed blocks with the allocator in the sizes decoding needed. Handing them
            # back first lets the update's larger tensors find room instead of failing on a fragmented card.
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated() / 2**30
            self.base_update_gb = max(self.base_update_gb, base)
        self.head.train()
        try:
            self.gradient_steps()
        except torch.OutOfMemoryError:
            # Serving goes on with the head as it is; the count goes into the results, so a run in which
            # learning silently did not happen cannot be mistaken for one in which it did not help.
            self.skipped_out_of_memory += 1
            if not self.out_of_memory_note:
                self.out_of_memory_note = (f"{base:.2f} GB in use before the update, "
                                           f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB at its peak, "
                                           f"episodes of {[len(e.taps) for e in self.buffer]} positions, "
                                           f"{[len(e.siblings) for e in self.buffer]} rejected children")
            torch.cuda.empty_cache()
        self.opt.zero_grad(set_to_none=True)
        self.head.eval()
        sync(dev)
        if on_gpu:
            self.peak_update_gb = max(self.peak_update_gb, torch.cuda.max_memory_allocated() / 2**30)
        self.seconds["update"] += time.perf_counter() - t0 - self.replayed_in_update

    def gradient_steps(self) -> None:
        self.replayed_in_update = replayed = 0.0
        with torch.enable_grad():
            for _ in range(self.updates):
                self.opt.zero_grad(set_to_none=True)
                for _ in range(self.batch):
                    if self.policy == "replay" and self.rng.random() < self.replay_rate:
                        before = self.seconds["replay_target"]
                        ep = self.replay_episode()
                        replayed += self.seconds["replay_target"] - before
                    else:
                        ep = self.rng.choice(self.buffer).to(self.head.fc.weight.device)
                    loss = self.episode_loss(ep)
                    if loss is None:
                        continue
                    (loss / self.batch).backward()
                    self.losses.append(loss.item())
                torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0)   # one odd request cannot move the head far
                self.opt.step()
                self.replayed_in_update = replayed
