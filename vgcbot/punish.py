"""Which moves the network likes can be punished by a reply it does not think of?

The counted search (vgcbot.counted) looks at the six replies the network finds likeliest.
A strong player's answer can be another one. So for each of our best candidates this lets
the opponent know our choice and tries every legal reply:

1. The scan: one copy per reply with average damage, every move hitting and no luck, scored
   by the network from both seats.
2. Of hundreds of scan scores the lowest is often just a misjudged position. So the `top`
   replies that beat every known one are scanned again with `guesses` new guesses of the
   opponent's hidden stats and back Pokémon; the drop they still show, on average, counts.
3. The candidate loses `weight` of the drop. Both sides choose at once, so the whole drop
   would be too much: a bot that is sure of being read never attacks.

Checked by playing flagged positions to the end with real dice (36 of them, 40 games for
each reply): drops of 0.2 or more after step 2 were real in 10 of 10, with 0.19 of win
chance lost on average; the smaller they are, the more are false. The real drop was about
0.7 of the one found (`trust`).
"""

from __future__ import annotations

import time

import numpy as np

from . import fast as fastobs
from .actions import SWITCH_END, decode_action, joint_mask_np
from .sim import engine_belief


def replies(obs: dict) -> list[tuple[int, int]]:
    """Every legal pair of actions, without attacks on one's own partner."""
    def sane(a, slot):
        if a < SWITCH_END:
            return True
        d = decode_action(a)
        if d["target"] != -(2 - slot):  # the partner: slot 0's is -2, slot 1's -1
            return True
        mon = int(obs["own_active_idx"][slot])
        return mon < 0 or not _damaging(int(obs["moves"][mon, d["move"]]))

    m1, m2 = obs["mask"]
    firsts = [int(a) for a in np.flatnonzero(m1) if sane(int(a), 0)] or [int(a) for a in np.flatnonzero(m1)]
    return [(a, int(b)) for a in firsts for b in np.flatnonzero(joint_mask_np(m2, a)) if sane(int(b), 1)]


def _damaging(move: int) -> bool:
    from . import belief as B
    from . import damage as D

    name = B.move_name(move)
    return bool(name) and D.move_entry(name).get("category") != "Status"


def _add(s, n, ours, theirs, **kw):
    s.add(n.m.b, engine_belief(n.m, 0).inner, engine_belief(n.m, 1).inner, n.side,
          [fastobs.choice(n.raw[0], *c) for c in ours], [fastobs.choice(n.raw[1], *c) for c in theirs], [n.seed], **kw)


def scan(counted, n, ours, theirs) -> np.ndarray:
    """[ours, theirs]: our win chance with average damage, both seats' view; nan: not playable."""
    from .counted import rust_search

    s = rust_search(counted.batcher, lambda s: _add(s, n, ours, theirs, count=False, average=True), counted.threads)
    counted.copies += s.copies
    batch = s.values(both=True)
    v = iter(np.array(counted.batcher.run_arrays("value", batch) if batch is not None else []).reshape(-1, 2))
    out = np.full((len(ours), len(theirs)), np.nan)
    for _, c, o, _, r in s.leaves():
        if r is None:
            a, b = next(v)
            out[c, o] = (a + 1 - b) / 2
        elif r >= 0:
            out[c, o] = r
    return out


def rescore(counted, n, rule) -> None:
    """Fills a searched node's `danger` and takes the drops off its scores."""
    if n.table is None or n.table.shape != (len(n.cands), len(n.opp)):
        return
    t0 = time.perf_counter()
    known = [c for c, _ in n.opp]
    every = known + [c for c in replies(n.opp_obs) if c not in set(known)]
    n.danger = [None] * len(n.cands)
    others = []  # the same position with other guesses of what is hidden
    order = [0] + [int(i) for i in np.argsort([-s for s in n.scores], kind="stable") if i != 0]
    for c in order[: rule.candidates]:
        if rule.seconds is not None and time.perf_counter() - t0 > rule.seconds:
            break
        v = scan(counted, n, [n.cands[c]], every)[0]
        if np.isnan(v[: len(known)]).all():
            continue
        worst = int(np.nanargmin(v[: len(known)]))
        new = np.where(np.isnan(v), np.inf, v)
        new[: len(known)] = np.inf
        found = [int(o) for o in np.argsort(new)[: rule.top] if new[o] < v[worst] - rule.drop]
        if not found:
            continue
        while len(others) < rule.guesses:
            others.append(counted.node(n.m, n.side, n.m.agents[n.side]))
        again = np.array([scan(counted, x, [n.cands[c]], [known[worst]] + [every[o] for o in found])[0] for x in others])
        # a reply that a guess does not have (a switch to another Pokémon) costs nothing there
        drops = np.nan_to_num(again[:, :1] - again[:, 1:]).mean(0)
        k = int(drops.argmax())
        if drops[k] >= rule.drop:
            n.danger[c] = every[found[k]], rule.trust * float(drops[k])
    n.scores = [s - rule.weight * d[1] if d and s >= 0 else s for s, d in zip(n.scores, n.danger)]
    n.value = max(n.scores)
