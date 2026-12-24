"""The calculated mix, light enough for training: each turn as a small game, solved.

vgcbot.secure looks at every legal reply and counts knockout chances; that takes seconds a turn.
This plays our `options` likeliest pairs (varied, punish.varied) against `replies` of theirs, half
their likeliest and half drawn from the rest, once each with average damage, and solves that table: the
mix that holds up best against an opponent who knows it. The option to play is drawn from the mix,
and `known` tells an opponent the mix (not the draw), as vgcbot.abuser wants it; or the network
learns the mix and plays without it (train_ppo --teach-p).
"""

from __future__ import annotations

import random

import numpy as np

from . import fast as fastobs
from .counted import Counted, available, regret_matching
from .punish import replies, scan_many, spare_partner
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


def solve_near(table, prior, *, beta: float = 0.02, foe: float = 0.01, step: float = 0.1, iterations: int = 1500):
    """The mix to teach: what holds up against their best mix, while straying from `prior` (the network's
    own probabilities) costs `beta` times the KL divergence. Options worth the same keep the network's odds;
    one that is 2 * beta better gains a factor e^2. Magnetic mirror descent (Sokota et al. 2023), with their
    side pulled to uniform by `foe`; its last iterate converges, so nothing is averaged."""
    m = np.asarray(table, np.float64)
    lp = np.log(np.maximum(np.asarray(prior, np.float64), 1e-6))
    lp -= np.log(np.exp(lp).sum())
    a, b = lp.copy(), np.full(m.shape[1], -np.log(m.shape[1]))
    lu = b.copy()

    def norm(v):
        v = v - v.max()
        return v - np.log(np.exp(v).sum())

    for _ in range(iterations):
        x, y = np.exp(a), np.exp(b)
        a, b = (norm((a + step * (m @ y + beta * lp)) / (1 + step * beta)),
                norm((b + step * (foe * lu - x @ m)) / (1 + step * foe)))
    x = np.exp(a)
    return x, float((x @ m).min())


class Mixed:
    """A sim.play hook that solves turns of `agent`. play: it plays the mix. Otherwise it leaves the game alone
    and keeps what it found in `records`, for the network to learn (train_ppo --teach-p): a share `p` of the
    turns, {"obs", "a1", "a2" (the options), "target" (the mix), "prior", "value", "table"}. near: solve_near's mix.
    learn: it plays the mix and keeps it as well (train_ppo --mix-play). The turn then goes into the agent's episode
    as "mixed", so that the win chances are learned from games played with the search, and the record has "mass",
    the chance the network gave the options together: what is left for the others should stay as it was."""

    fast = True

    def __init__(self, agent: Agent, *, options: int = 8, other: int = 3, replies: int = 20, pure: bool = False,
                 near: bool = False, play: bool = True, learn: bool = False, p: float = 1.0, seed: int = 0, threads: int = 1):
        if not available():
            raise RuntimeError("the calculated mix needs pikapro with the search in Rust (scripts/build_pikapro.sh)")
        self.agent, self.me = agent, quiet(agent)
        self.k, self.other, self.n, self.pure, self.near = options, other, replies, pure, near
        self.play, self.learn, self.p = play, learn, p
        self.rng = random.Random(seed ^ 0x313C)
        self.search = Counted(agent.batcher, seed=seed, threads=threads)
        self.known: dict = {}  # (id of the match, side) -> (pairs, their chances) of this round, when played
        self.records: list[dict] = []
        self._todo: list = []
        self.turns = 0
        self.support: list[int] = []  # how many options each mix had

    def __call__(self, i: int, m) -> None:
        for s in (0, 1):
            if (m.agents[s] is self.agent and s not in m.planned
                    and all(m.need[q] and m.b.request_kind(q) == "move" for q in (0, 1))
                    and (self.p >= 1 or self.rng.random() < self.p)):
                self._todo.append((m, s))

    def after(self) -> None:
        self.known.clear()
        todo, self._todo = self._todo, []
        if not todo:
            return
        nodes = [self.search.node(m, s, self.me) for m, s in todo]
        views = [fast_obs(m, s) for m, s in todo]
        nets = expand(self.agent.batcher, [o for v, n in zip(views, nodes) for o in (fastobs.strip(v), n.opp_obs)], 128)
        jobs = []
        for (m, s), n, mine, (cands, prior, v), (theirs, _, _) in zip(todo, nodes, views, nets[::2], nets[1::2]):
            odds = dict(zip(cands, prior))
            cands, prior = spare_partner(mine, cands, prior, self.k, self.other)
            if len(cands) < 2:
                continue
            likely, _ = spare_partner(n.opp_obs, theirs, np.ones(len(theirs)), self.n // 2)
            rest = [c for c in replies(n.opp_obs) if c not in set(likely)]
            foes = likely + self.rng.sample(rest, min(self.n - len(likely), len(rest)))
            jobs.append((m, s, n, mine, cands, prior, foes, odds, v))
        for (m, s, n, mine, cands, prior, _, odds, v), t in zip(jobs, scan_many(self.search, [(j[2], j[4], j[6]) for j in jobs])):
            rows, cols = ~np.isnan(t).all(1), ~np.isnan(t).all(0)
            if rows.sum() < 2 or not cols.any():
                continue
            cands, prior = [c for c, k in zip(cands, rows) if k], prior[rows] / prior[rows].sum()
            t = t[rows][:, cols]
            t = np.where(np.isnan(t), np.nanmean(t, 0), t)
            x, value = solve_near(t, prior) if self.near else solve(t, prior, pure=self.pure)
            self.turns += 1
            self.support.append(int((x > 0.05).sum()))
            if self.play:
                self.known[id(m), s] = [(c, float(q)) for c, q in zip(cands, x) if q > 0]
                a1, a2 = self.rng.choices(cands, weights=x.tolist())[0]
                m.planned[s] = fastobs.choice(mine, a1, a2)
                if self.learn:
                    o = fastobs.strip(mine)
                    m.record(s, {"kind": "turn", "obs": o, "a1": a1, "a2": a2, "logp": float(np.log(max(odds[a1, a2], 1e-12))),
                                 "value": v, "phi": fastobs.potential(o), "turn": m.b.turn, "force": False, "mixed": True})
            if self.learn or not self.play:
                a = np.array(cands, np.int64)
                self.records.append({"kind": "mix", "obs": fastobs.strip(mine), "a1": a[:, 0], "a2": a[:, 1],
                                     "target": x.astype(np.float32), "prior": prior.astype(np.float32),
                                     "value": value, "before": float((prior @ t).min()),
                                     "table": t.astype(np.float16)})
                if self.learn:
                    self.records[-1]["mass"] = float(min(1.0, sum(odds[c] for c in cands)))
