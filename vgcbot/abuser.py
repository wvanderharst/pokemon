"""An opponent that knows the bot's habits, to train against.

Copies of the bot share its habits and do not punish them, and an exploiter trained on won and
lost games finds few. This one needs no training: it is the bot's own network, but whenever both
sides choose a turn, it reads the bot's probabilities for that very turn (not which action will
be drawn, nor what is hidden from it), plays its options against the likeliest of them in copies
of the battle with average damage, and takes the best on average. Being predictable then costs
the bot games, which is all PPO needs to unlearn it.

    train_ppo --abuse-frac 0.1      # this share of the games, with --workers

It sees `replies` of its legal pairs of actions: half its likeliest, half drawn from the rest,
so that no habit is safe because one answer to it was never looked at.
"""

from __future__ import annotations

import random

import numpy as np

from . import fast as fastobs
from .counted import available, rust_search
from .punish import replies, spare_partner
from .search import expand
from .sim import Agent, engine_belief, fast_obs, quiet

LABEL = "abuse"


class Abuser:
    """A sim.play hook that chooses the turns of `agent` against `learner`."""

    fast = True

    def __init__(self, agent: Agent, learner: Agent, *, options: int = 4, replies: int = 14, min_prob: float = 0.05,
                 seed: int = 0, threads: int = 1, known: dict | None = None):
        """known: (id of the match, side) -> the mix a search has the learner play this turn (vgcbot.mixed),
        which it then answers instead of the network's."""
        if not available():
            raise RuntimeError("the abuser needs pikapro with the search in Rust (scripts/build_pikapro.sh)")
        self.agent, self.learner = agent, learner
        self.k, self.n, self.min_prob, self.threads = options, replies, min_prob, threads
        self.known = {} if known is None else known
        self.rng = random.Random(seed ^ 0xAB05E)
        self.me = quiet(agent)
        self._todo: list = []
        self.turns = self.boards = 0

    def __call__(self, i: int, m) -> None:
        for s in (0, 1):
            if (m.agents[s] is self.agent and m.agents[1 - s] is self.learner and s not in m.planned
                    and all(m.need[q] and m.b.request_kind(q) == "move" for q in (0, 1))):
                self._todo.append((m, s))

    def after(self) -> None:
        todo, self._todo = self._todo, []
        if not todo:
            return
        batcher = self.agent.batcher
        both = [(fast_obs(m, s), fast_obs(m, 1 - s)) for m, s in todo]  # its view, the bot's
        nets = expand(batcher, [fastobs.strip(o) for pair in both for o in pair], 64, absolute=True)
        jobs = []
        for (m, s), (mine, theirs), own, bot in zip(todo, both, nets[::2], nets[1::2]):
            told = self.known.get((id(m), 1 - s))
            pairs = sorted(told, key=lambda x: -x[1]) if told else zip(bot[0], bot[1])
            habit = [(c, p) for c, p in pairs if p >= self.min_prob][: self.k] or [(bot[0][0], 1.0)]
            likely, _ = spare_partner(mine, own[0], own[1], self.n // 2)
            rest = [c for c in replies(mine) if c not in set(likely)]
            opts = likely + self.rng.sample(rest, min(self.n - len(likely), len(rest)))
            if len(opts) > 1:
                seed = self.rng.randrange(2**31)
                jobs.append((m, s, m.fork([self.me, self.me], seed=seed, respec_for=s, fast=True), mine, theirs, opts, habit, seed))
        if not jobs:
            return

        def add(search):
            for _, s, f, mine, theirs, opts, habit, seed in jobs:
                search.add(f.b, engine_belief(f, 0).inner, engine_belief(f, 1).inner, s,
                           [fastobs.choice(mine, *c) for c in opts], [fastobs.choice(theirs, *c) for c, _ in habit],
                           [seed], count=False, average=True)

        search = rust_search(batcher, add, self.threads)
        batch = search.values()
        values = iter(batcher.run_arrays("value", batch) if batch is not None else [])
        tables = [np.full((len(j[5]), len(j[6])), np.nan) for j in jobs]
        for k, c, o, _, r in search.leaves():
            r = next(values) if r is None else r
            if r >= 0:
                tables[k][c, o] = r
        self.boards += search.copies
        for (m, s, _, mine, _, opts, habit, _), t in zip(jobs, tables):
            p = np.array([q for _, q in habit])
            ok = ~np.isnan(t)
            with np.errstate(invalid="ignore"):
                score = np.where(ok, t, 0) @ p / (ok @ p)
            if np.isnan(score).all():
                continue
            m.planned[s] = fastobs.choice(mine, *opts[int(np.nanargmax(score))])
            self.turns += 1


class Hooks:
    """Several sim.play hooks as one."""

    def __init__(self, *hooks):
        self.hooks = [h for h in hooks if h is not None]
        self.fast = all(getattr(h, "fast", False) for h in self.hooks)

    def __call__(self, i, m):
        for h in self.hooks:
            h(i, m)

    def after(self):
        for h in self.hooks:
            if hasattr(h, "after"):
                h.after()
