"""Search at team preview: which four to bring, and which two to lead with.

Our likeliest line-ups (the network's preview policy) meet the opponent's likeliest ones
(the same network from their seat). Every pairing is started in a copy of the battle, the
opponent's stats a guess, and scored at turn 1 by the win chance the network gives, the
mean of both seats' views: each knows its own back Pokémon. The choice is made from that
table by the average against their likely line-ups (PREVIEW_RULE).
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from .actions import N_PICKS, N_TEAM
from .batcher import InferenceBatcher
from . import fast as fastobs
from .counted import Robust, _Job, _resolve, available, robust_choice, robust_scores, rust_search
from .encoder import collate, encode_battle
from .policy import to_torch
from .sim import _Match, engine_belief, fast_obs

# the best average against their likely line-ups. 600 games each against the same network without
# any search: this 56.2% +-4.0; keeping the network's own unless 0.02 better 55.3%, also half the
# worst case 55.3%, that with regret matching's replies 53.8% (no proven difference between them)
PREVIEW_RULE = Robust(reply="prior", cover=0.0, margin=0.0, window=0.0)


@lru_cache(maxsize=1)
def _orders() -> tuple[np.ndarray, np.ndarray, int]:
    """Every ordered pick of four, and which line-up (leads, back; order aside) it is."""
    orders = np.array(list(itertools.permutations(range(N_TEAM), N_PICKS)))
    ids: dict = {}
    group = np.array([ids.setdefault((frozenset(o[:2]), frozenset(o[2:])), len(ids)) for o in orders.tolist()])
    return orders, group, len(ids)


def expand_previews(batcher: InferenceBatcher, obs_list: list[dict], k: int) -> list[tuple[list[list[int]], np.ndarray]]:
    """For each preview: its k likeliest line-ups (each in its likeliest order; the greedy
    network's own picks first) and their probabilities."""
    orders, group, n = _orders()
    model = batcher.model
    with torch.inference_mode(), batcher._autocast():
        obs = to_torch(collate(obs_list), batcher.device)
        h, _ = model.encode(obs)
        o = torch.as_tensor(orders, device=h.device)
        avail = obs["preview_mask"].unsqueeze(1).expand(-1, len(orders), -1).clone()
        logp = torch.zeros(len(obs_list), len(orders), device=h.device)
        for r in range(0, len(obs_list)):  # all orders of one preview at once
            hr = h[r : r + 1].expand(len(orders), -1, -1)
            q = model.preview_start(hr)
            for j in range(N_PICKS):
                s = model.preview_scores(hr, q).float().masked_fill(~avail[r], -1e9)
                logp[r] += F.log_softmax(s, -1).gather(1, o[:, j : j + 1]).squeeze(1)
                avail[r].scatter_(1, o[:, j : j + 1], False)
                if j + 1 < N_PICKS:
                    q = model.preview_next(hr, q, o[:, j], j + 1)
        p = logp.exp().cpu().numpy().astype(np.float64)
        greedy = batcher.preview_batch(obs_list) if batcher.greedy else None
    out = []
    for r in range(len(obs_list)):
        tot = np.bincount(group, weights=p[r], minlength=n)
        best = np.argsort(-tot, kind="stable")[:k].tolist()
        rows = [max(np.flatnonzero(group == g), key=lambda i: p[r, i]) for g in best]
        picks, probs = [orders[i].tolist() for i in rows], tot[best]
        if greedy is not None:
            own = list(greedy[r][0])
            g = int(group[np.flatnonzero((orders == own).all(1))[0]])
            at = best.index(g) if g in best else len(best) - 1
            for seq in (picks, best):
                seq.insert(0, seq.pop(at))
            probs = np.concatenate([[tot[g]], np.delete(probs, at)])
            picks[0] = own
        keep = probs > 1e-9
        keep[0] = True
        out.append(([x for x, ok in zip(picks, keep) if ok], probs[keep]))
    return out


def team_message(battle, picks: list[int]) -> str:
    """The /team message, the picks marked as brought (as NeuralPlayer.preview_message)."""
    team = list(battle.team.values())
    for i in picks:
        team[i]._selected_in_teampreview = True
    return "/team " + "".join(str(i + 1) for i in picks)


@dataclass
class PreviewNode:
    m: _Match  # a copy of the battle at team preview, with the opponent's stats guessed
    side: int
    obs: dict
    opp_obs: dict
    cands: list = field(default_factory=list)  # our line-ups, the network's own first
    prior: object = None
    opp: list = field(default_factory=list)  # (their line-up, probability)
    table: object = None  # [ours, theirs] our win chance
    scores: list = field(default_factory=list)
    mix: object = None


class PreviewSearch:
    def __init__(self, batcher: InferenceBatcher, *, candidates: int = 8, opponent_options: int = 8,
                 rule: Robust = PREVIEW_RULE, seed: int = 0, rust: bool | None = None, threads: int | None = None):
        self.rust, self.threads = available() if rust is None else rust, threads  # as counted.Counted
        self.batcher, self.k, self.o, self.rule = batcher, candidates, opponent_options, rule
        self.rng = random.Random(seed)
        self.copies = 0

    def node(self, m: _Match, side: int, me) -> PreviewNode:
        seed = self.rng.randrange(2**31)
        if self.rust:
            snap = m.fork([me, me], seed=seed, respec_for=side, fast=True)
            return PreviewNode(snap, side, *(fastobs.strip(fast_obs(snap, s)) for s in (side, 1 - side)))
        snap = m.fork([me, me], seed=seed, respec_for=side)
        return PreviewNode(snap, side, encode_battle(m.feeders[side].battle), encode_battle(snap.feeders[1 - side].battle))

    def search(self, nodes: list[PreviewNode]) -> list[int]:
        """Fills the nodes; returns the line-up to play for each."""
        if not nodes:
            return []
        mine = expand_previews(self.batcher, [n.obs for n in nodes], self.k)
        theirs = expand_previews(self.batcher, [n.opp_obs for n in nodes], self.o)
        for n, (c, p), (oc, op) in zip(nodes, mine, theirs):
            n.cands, n.prior = c, p
            n.opp = list(zip(oc, (op / op.sum()).tolist()))
            n.table = np.full((len(c), len(oc)), np.nan)
        for n, i, j, v in (self._play_rust if self.rust else self._play)(nodes):
            n.table[i, j] = v
        out = []
        for n in nodes:
            t = n.table
            if np.isnan(t).any():  # a copy failed: keep the network's own choice
                n.scores, out = [0.0] * len(n.cands), out + [0]
                continue
            u, n.mix = robust_scores(t, np.array([p for _, p in n.opp]), self.rule)
            n.scores = u.tolist()
            out.append(robust_choice(u, n.mix, self.rule, self.rng, np.asarray(n.prior)))
        return out

    def _play_rust(self, nodes: list[PreviewNode]) -> list[tuple]:
        """_play in Rust (rust/vgcbot_search.rs)."""
        def add(s):
            for n in nodes:
                ours, theirs = ([fastobs.preview_choice(x) for x in xs] for xs in (n.cands, [x for x, _ in n.opp]))
                seeds = [self.rng.randrange(2**31) for _ in range(len(ours) * len(theirs))]
                s.add(n.m.b, engine_belief(n.m, 0).inner, engine_belief(n.m, 1).inner, n.side, ours, theirs, seeds,
                      count=False)

        s = rust_search(self.batcher, add, self.threads)
        self.copies += s.copies
        batch = s.values(both=True)
        v = np.array(self.batcher.run_arrays("value", batch) if batch is not None else [], np.float64).reshape(-1, 2)
        ok = [x for x in s.leaves() if x[4] is None]
        return [(nodes[k], i, j, (a + 1 - b) / 2) for (k, i, j, _, _), (a, b) in zip(ok, v)]

    def _play(self, nodes: list[PreviewNode]) -> list[tuple]:
        """Starts every pairing: (node, ours, theirs, our win chance at turn 1)."""
        jobs = []
        for n in nodes:
            c, oc = n.cands, [x for x, _ in n.opp]
            n.m.freeze()
            for i, a in enumerate(c):
                for j, b in enumerate(oc):
                    m = n.m.fork(seed=self.rng.randrange(2**31))
                    first = {n.side: team_message(m.feeders[n.side].battle, a),
                             1 - n.side: team_message(m.feeders[1 - n.side].battle, b)}
                    jobs.append((n, i, j, _Job(m, n.side, first, 0, 0)))
        self.copies += len(jobs)
        _resolve([x[3] for x in jobs], self.batcher)
        ok = [x for x in jobs if x[3].m.error is None and not x[3].m.b.over]
        views = [encode_battle(x[3].m.feeders[s].battle) for x in ok for s in (x[0].side, 1 - x[0].side)]
        v = np.array(self.batcher.value_batch(views), np.float64).reshape(-1, 2) if views else np.zeros((0, 2))
        return [(n, i, j, (a + 1 - b) / 2) for (n, i, j, _), (a, b) in zip(ok, v)]
