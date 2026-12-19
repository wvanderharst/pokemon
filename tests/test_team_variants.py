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


def test_population_keeps_originals_and_breeds_winners(tmp_path):
    from types import SimpleNamespace

    from vgcbot.team_population import TeamPopulation

    teams = load_pool("data/teams_tournament.packed")[:60]
    pop = TeamPopulation(teams, extra=1.0, family_cap=2, min_games=4, children=0.5, seed=1)
    for it in range(1, 30):
        pool = pop.pool()
        # team 0's family always wins, everyone else is a coin flip
        res = []
        rng = random.Random(it)
        for _ in range(200):
            a, b = rng.choice(pool), rng.choice(pool)
            fa, fb = pop.members[a].family, pop.members[b].family
            w = 0 if fa == 0 and fb != 0 else 1 if fb == 0 and fa != 0 else rng.randrange(2)
            res.append(SimpleNamespace(error=None, teams=(a, b), a_side=0, winner=w))
        pop.decay()
        pop.record(res)
        pop.step(it)
    assert all(t in pop.members for t in teams)  # the anchor stays
    assert len(pop.members) <= pop.size
    fam = [m.family for m in pop.members.values() if not m.original]
    assert fam.count(0) <= 2  # the family cap holds variety
    assert len(set(fam)) > 20
    pop.save(tmp_path / "p.json")
    again = TeamPopulation(teams, extra=1.0, family_cap=2, seed=1)
    again.load(tmp_path / "p.json")
    assert set(again.members) == set(pop.members)
