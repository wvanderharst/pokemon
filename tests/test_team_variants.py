"""Team variants: legal, mostly one small change, a fresh pool every seed."""

import random

from vgcbot import team_variants as TV
from vgcbot.belief import MAX_PER_STAT, MAX_POINTS
from vgcbot.teams import load_pool


def _changes(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a.split("]"), b.split("]")))


def test_evolve_is_small_and_legal():
    teams = load_pool("data/teams_tournament.packed")[:400]
    ev = TV.Evolver(teams)
    rng = random.Random(0)
    n_changes = []
    for _ in range(300):
        t = rng.choice(teams)
        v = TV.evolve(t, ev.spreads, ev.mons, rng)
        fs = [m.split("|") for m in v.split("]")]
        assert len(fs) == 6
        assert len({TV._species(f) for f in fs}) == 6  # species clause
        items = [TV._item(f) for f in fs if TV._item(f)]
        assert len(items) == len(set(items))  # item clause
        for f in fs:
            p = TV._points(f[TV.EVS])
            assert max(p) <= MAX_PER_STAT and sum(p) <= MAX_POINTS
        n_changes.append(_changes(t, v))
    assert max(n_changes) <= 3
    assert sum(1 for c in n_changes if c <= 1) > 0.5 * len(n_changes)  # mostly subtle


def test_a_fresh_pool_every_seed():
    teams = load_pool("data/teams_tournament.packed")[:300]
    ev = TV.Evolver(teams, original=1 / 3)
    a, b = ev.pool(1), ev.pool(2)
    assert len(a) == len(b) == len(teams)
    assert a != b
    orig = sum(t in set(teams) for t in a) / len(a)
    assert 0.25 < orig < 0.7
