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
   would be too much: a bot that is sure of being read never attacks. Except when the reply
   as good as decides the game (a drop of `big` that leaves at most `lost`): then the whole
   drop counts, and the network's own choice is not preferred (counted.robust_choice).
   If all six of our options are lost so, our `more` next likeliest are searched as well.

Checked by playing flagged positions to the end with real dice (36 of them, 40 games for
each reply): drops of 0.2 or more after step 2 were real in 10 of 10, with 0.19 of win
chance lost on average; the smaller they are, the more are false. The real drop was about
0.7 of the one found (`trust`).
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from . import fast as fastobs
from .actions import SWITCH_END, decode_action, joint_mask_np
from .search import expand
from .sim import engine_belief


def hits_partner(obs: dict, a: int, slot: int) -> bool:
    """The slot's action aims a damaging move at its own partner."""
    if a < SWITCH_END:
        return False
    d = decode_action(a)
    mon = int(obs["own_active_idx"][slot])
    # the partner: slot 0's is -2, slot 1's -1
    return d["target"] == -(2 - slot) and mon >= 0 and _damaging(int(obs["moves"][mon, d["move"]]))


def kind(obs: dict, c) -> tuple:
    """What a pair of actions amounts to, per Pokémon: protecting, switching, supporting, or
    attacking (and whom). An opponent answers these; Mega or not, or which attack, matters less."""
    from . import belief as B
    from . import damage as D

    out = []
    for slot, a in enumerate(c):
        d = decode_action(int(a))
        if d["kind"] != "move":
            out.append(d["kind"])
            continue
        mon = int(obs["own_active_idx"][slot])
        name = B.move_name(int(obs["moves"][mon, d["move"]])) if mon >= 0 else None
        e = D.move_entry(name) if name else {}
        out.append("protect" if e.get("stallingMove") else "support" if e.get("category") == "Status"
                   else f"attack {d['target']}")
    return tuple(out)


def varied(cands: list, ok: list[int], k: int, other: int) -> list[int]:
    """The first k of `ok`, and after them the likeliest pairs it takes to have `other` (where
    there are any) in which a Pokémon does something else than in the first: with the likeliest
    pairs alone, an action the network is sure of (Protect against Fake Out) is in all of them
    and never questioned."""
    keep = ok[:k]
    for s in (0, 1):
        top = cands[ok[0]][s]
        for i in ok[k:]:
            if sum(cands[j][s] != top for j in keep) >= other:
                break
            if cands[i][s] != top and i not in keep:
                keep.append(i)
    return keep


def spare_partner(obs: dict, cands: list, prior, k: int, other: int = 0):
    """The first k candidates without attacks on our own partner, but always the network's own
    choice; and their priors. In a nearly won position every option scores the same, and the
    search would play one now and then. other: see `varied`."""
    ok = [i for i, c in enumerate(cands) if i == 0 or not any(hits_partner(obs, a, s) for s, a in enumerate(c))]
    keep = varied(cands, ok, k, other)
    p = np.asarray(prior)[keep]
    return [cands[i] for i in keep], p / p.sum()


def replies(obs: dict) -> list[tuple[int, int]]:
    """Every legal pair of actions, without attacks on one's own partner."""
    sane = lambda a, slot: not hits_partner(obs, a, slot)  # noqa: E731
    m1, m2 = obs["mask"]
    firsts = [int(a) for a in np.flatnonzero(m1) if sane(int(a), 0)] or [int(a) for a in np.flatnonzero(m1)]
    return [(a, int(b)) for a in firsts for b in np.flatnonzero(joint_mask_np(m2, a)) if sane(int(b), 1)]


def _damaging(move: int) -> bool:
    from . import belief as B
    from . import damage as D

    name = B.move_name(move)
    return bool(name) and name != "pollenpuff" and D.move_entry(name).get("category") != "Status"


def _add(s, n, ours, theirs, **kw):
    s.add(n.m.b, engine_belief(n.m, 0).inner, engine_belief(n.m, 1).inner, n.side,
          [fastobs.choice(n.raw[0], *c) for c in ours], [fastobs.choice(n.raw[1], *c) for c in theirs], [n.seed], **kw)


def scan(counted, n, ours, theirs) -> np.ndarray:
    """[ours, theirs]: our win chance with average damage, both seats' view; nan: not playable."""
    return scan_many(counted, [(n, ours, theirs)])[0]


def scan_many(counted, jobs) -> list[np.ndarray]:
    """`scan` of several positions, (node, ours, theirs) each, in the same passes of the network."""
    from .counted import rust_search

    if not jobs:
        return []

    def add(s):
        for n, ours, theirs in jobs:
            _add(s, n, ours, theirs, count=False, average=True)

    s = rust_search(counted.batcher, add, counted.threads)
    counted.copies += s.copies
    batch = s.values(both=True)
    v = iter(np.array(counted.batcher.run_arrays("value", batch) if batch is not None else []).reshape(-1, 2))
    out = [np.full((len(ours), len(theirs)), np.nan) for _, ours, theirs in jobs]
    for k, c, o, _, r in s.leaves():
        if r is None:
            a, b = next(v)
            out[k][c, o] = (a + 1 - b) / 2
        elif r >= 0:
            out[k][c, o] = r
    return out


def count(counted, n, ours, theirs) -> np.ndarray:
    """[ours, theirs]: our win chance with the knockout chances counted; nan: not playable."""
    from .counted import rust_search

    s = rust_search(counted.batcher, lambda s: _add(s, n, ours, theirs, uncertain=counted.uncertain,
                                                    min_weight=counted.min_weight), counted.threads)
    counted.copies += s.copies
    batch = s.values(both=True)
    v = iter(np.array(counted.batcher.run_arrays("value", batch) if batch is not None else []).reshape(-1, 2))
    tot, w = np.zeros((2, len(ours), len(theirs)))
    for _, c, o, p, r in s.leaves():
        if r is None:
            a, b = next(v)
            r = (a + 1 - b) / 2
        if r >= 0:
            tot[c, o] += p * r
            w[c, o] += p
    return np.where(w > 0, tot / np.maximum(w, 1e-12), np.nan)


def widen(counted, n, more: int) -> None:
    """Adds our `more` next likeliest pairs of actions to a searched node."""
    from .counted import robust_scores

    cands, prior, _ = expand(counted.batcher, [n.obs], len(n.cands) + more)[0]
    cands, prior = spare_partner(n.obs, cands, prior, len(cands))
    prior = dict(zip(cands, prior))
    new = [c for c in cands if c not in set(n.cands)]
    if not new:
        return
    tot, w = np.zeros((2, len(new), len(n.opp)))
    for _, c, o, p, v in counted._play_rust([dataclasses.replace(n, cands=new)], 1):
        if v is not None:
            tot[c, o] += p * v
            w[c, o] += p
    ok = (w > 0).all(1)
    if not ok.any():
        return
    n.table = np.concatenate([n.table, tot[ok] / w[ok]])
    n.cands = n.cands + [c for c, k in zip(new, ok) if k]
    n.prior = np.array([prior.get(c, 0.0) for c in n.cands])
    u, n.mix = robust_scores(n.table, np.array([p for _, p in n.opp]), counted.robust)
    n.scores = [float(a) for a in u]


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
    wide = None
    lost = set()  # candidates a reply turns into a loss
    i = -1
    while (i := i + 1) < len(order):
        c = order[i]
        if i >= rule.candidates and not lost:
            break  # with one lost, look at the rest too: the choice may fall on them
        if rule.seconds is not None and time.perf_counter() - t0 > rule.seconds:
            for x in order[i:] if n.cands is wide else ():
                n.scores[x] = -1.0  # added, but not looked at: no better than the ones known to lose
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
            left = again[:, 1 + k][~np.isnan(again[:, 1 + k])].mean()
            if drops[k] >= rule.big and left <= rule.lost:
                lost.add(c)
        if len(lost) == len(n.cands) and rule.more and n.cands is not wide:
            widen(counted, n, rule.more)  # every one is: look for a way out among less likely moves
            order += range(len(n.danger), len(n.cands))
            n.danger += [None] * (len(n.cands) - len(n.danger))
            wide = n.cands
    n.lost = lost
    n.scores = [s - (1.0 if c in lost else rule.weight) * d[1] if d and s >= 0 else s
                for c, (s, d) in enumerate(zip(n.scores, n.danger))]
    n.value = max(n.scores)
