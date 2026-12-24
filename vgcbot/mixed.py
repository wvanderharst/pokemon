"""The calculated mix, light enough for training: each turn as a small game, solved.

vgcbot.secure looks at every legal reply and counts knockout chances; that takes seconds a turn.
This plays our `options` likeliest pairs (varied, punish.varied) against `replies` of theirs, half
their likeliest and half drawn from the rest, once each with average damage, and solves that table by
regret matching: the mix that holds up best against an opponent who knows it. The option to play
is drawn from the mix. `known` tells an opponent the mix (not the draw), as vgcbot.abuser wants it.
"""

from __future__ import annotations

import random

import numpy as np

from . import fast as fastobs
from .counted import Counted, available, regret_matching
from .punish import replies, scan, spare_partner
from .search import expand
from .sim import Agent, fast_obs, quiet


def solve(table, prior, *, pull: float = 0.02, drop: float = 0.05, pure: bool = False, iterations: int = 1000):
    """(our mix, its worth against their best reply) for table [ours, theirs] of our win chances. pull: the win
    chance the network's preferences are worth, between equals; drop: less weight is not played; pure: the
    single option with the best worst case instead."""
    m = np.asarray(table, np.float64)
    p = m + pull * (np.asarray(prior) / np.max(prior))[:, None]
    if pure:
        x = np.eye(len(p))[int(np.argmax(p.min(1)))]
    else:
        x, _ = regret_matching(p, iterations)
        x = np.where(x >= drop, x, 0)
        x = x / x.sum() if x.sum() > 0 else np.eye(len(p))[int(np.argmax(p.min(1)))]
    return x, float((x @ m).min())


class Mixed:
    """A sim.play hook that plays the turns of `agent` by the calculated mix."""

    fast = True

    def __init__(self, agent: Agent, *, options: int = 8, other: int = 3, replies: int = 20, pure: bool = False,
                 seed: int = 0, threads: int = 1):
        if not available():
            raise RuntimeError("the calculated mix needs pikapro with the search in Rust (scripts/build_pikapro.sh)")
        self.agent, self.me = agent, quiet(agent)
        self.k, self.other, self.n, self.pure = options, other, replies, pure
        self.rng = random.Random(seed ^ 0x313C)
        self.search = Counted(agent.batcher, seed=seed, threads=threads)
        self.known: dict = {}  # (id of the match, side) -> (pairs, their chances) of this round
        self._todo: list = []
        self.turns = 0
        self.support: list[int] = []  # how many options each mix had

    def __call__(self, i: int, m) -> None:
        for s in (0, 1):
            if (m.agents[s] is self.agent and s not in m.planned
                    and all(m.need[q] and m.b.request_kind(q) == "move" for q in (0, 1))):
                self._todo.append((m, s))

    def after(self) -> None:
        self.known.clear()
        todo, self._todo = self._todo, []
        for m, s in todo:
            n = self.search.node(m, s, self.me)
            mine = fast_obs(m, s)
            (cands, prior, _), (theirs, _, _) = expand(self.agent.batcher, [fastobs.strip(mine), n.opp_obs], 128)
            cands, prior = spare_partner(mine, cands, prior, self.k, self.other)
            if len(cands) < 2:
                continue
            likely, _ = spare_partner(n.opp_obs, theirs, np.ones(len(theirs)), self.n // 2)
            rest = [c for c in replies(n.opp_obs) if c not in set(likely)]
            foes = likely + self.rng.sample(rest, min(self.n - len(likely), len(rest)))
            t = scan(self.search, n, cands, foes)
            rows, cols = ~np.isnan(t).all(1), ~np.isnan(t).all(0)
            if rows.sum() < 1 or not cols.any():
                continue
            cands = [c for c, k in zip(cands, rows) if k]
            t = t[rows][:, cols]
            t = np.where(np.isnan(t), np.nanmean(t, 0), t)
            x, _ = solve(t, prior[rows], pure=self.pure)
            self.known[id(m), s] = [(c, float(p)) for c, p in zip(cands, x) if p > 0]
            m.planned[s] = fastobs.choice(mine, *self.rng.choices(cands, weights=x.tolist())[0])
            self.turns += 1
            self.support.append(int((x > 0).sum()))
