"""A mix of moves that holds up against an opponent who knows it.

The robust search (vgcbot.counted.Robust) leans on the network's guess of the reply. A person
does not play like the network, and one who has learned the bot's habits answers those. So here
the opponent is taken to know our mix (not which option is drawn from it) and to be free to do
anything legal; what the network expects of them plays no part:

1. Our `candidates` likeliest pairs, varied (punish.varied), against every legal reply, one
   copy each with average damage, averaged over `guesses` guesses of what is hidden from us.
2. The mix that makes their best reply worth the least (regret matching). The replies that
   matter to it are played again with the knockout chances counted; solved again, until no
   other reply does better against the mix, or `replies` have been counted.
3. The option to play is drawn from the mix.

The network's own preferences only decide between options that are worth the same (`pull`).
"""

from __future__ import annotations

import numpy as np

from .punish import count, replies, scan, spare_partner
from .search import expand


def solve(counted, n, rule) -> None:
    """Fills a node's cands, opp (the replies that matter, with their weight), table, scores, mix."""
    from .counted import regret_matching

    n.secure = True

    (cands, prior, _), = expand(counted.batcher, [n.obs], 128)
    n.cands, n.prior = spare_partner(n.obs, cands, prior, rule.candidates, rule.other)
    theirs = replies(n.opp_obs)
    nodes = [n] + [counted.node(n.m, n.side, n.m.agents[n.side]) for _ in range(rule.guesses - 1)]

    def mean(f, xs):
        v = np.array([f(counted, x, n.cands, xs) for x in nodes])
        ok = ~np.isnan(v)
        # a guess in which a reply does not exist (a switch to another Pokémon) has no say in it
        return np.where(ok.any(0), np.where(ok, v, 0).sum(0) / np.maximum(ok.sum(0), 1), np.nan)

    m = mean(scan, theirs)
    keep = ~np.isnan(m).any(0)
    theirs, m = [x for x, k in zip(theirs, keep) if k], m[:, keep]
    if not theirs:  # nothing could be played: the network's choice
        n.opp, n.scores, n.mix, n.value = [], [0.0] * len(n.cands), np.eye(len(n.cands))[0], 0.0
        return
    pull = rule.pull * (n.prior / n.prior.max())[:, None]
    exact: list[int] = []
    for _ in range(4):
        x, y = regret_matching(m + pull, rule.iterations)
        value = x @ m
        want = [int(i) for i in np.argsort(value) if i not in exact and (y[i] > 0.05 or value[i] <= value.min() + 1e-9)]
        want = want[: min(4, rule.replies - len(exact))]
        if not want:
            break
        v = mean(count, [theirs[i] for i in want])
        m[:, want] = np.where(np.isnan(v), m[:, want], v)
        exact += want
    x, y = regret_matching(m + pull, rule.iterations)
    x = np.where(x >= rule.drop, x, 0)
    x = x / x.sum() if x.sum() > 0 else np.eye(len(x))[int(np.argmax(m.min(1)))]
    order = [int(i) for i in np.argsort(-y, kind="stable") if y[i] > 0.01] or [int(np.argmin(x @ m))]
    n.opp = [(theirs[i], float(y[i] / y[order].sum())) for i in order]
    n.table, n.mix = m[:, order], x
    n.scores = [float(a) for a in m @ y]  # each against their best mix
    n.value = float((x @ m).min())
