"""The damage calculator, the opponent stat belief, and search copies that cannot peek."""

import numpy as np
import pytest

from vgcbot import belief as B
from vgcbot import damage as D

pikapro = pytest.importorskip("pikapro")

from vgcbot import fast, sim  # noqa: E402
from vgcbot.encoder import encode_battle  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402

pytestmark = pytest.mark.skipif(not fast.available(), reason="pikapro without the vgcbot observation")


@pytest.fixture(scope="module")
def teams():
    return sim.usable_teams(load_pool()[:40])


def _match(teams, seed=1):
    h = sim.make_agent("heuristic")
    return sim._Match(sim.Game(h, h, "x"), 0, [teams[0], teams[1]], seed, sim.SimStats(), fast=True)


def _six(stats) -> tuple[int, ...]:
    return tuple(getattr(stats, k) for k in ("hp", "atk", "def", "spa", "spd", "spe"))


def _team(b, side):
    return list(b.state().sides[side].team)


def test_stat_formula_matches_the_engine(teams):
    """calc_stats (which the belief's hypotheses use) gives the engine's stats for any spread."""
    m = _match(teams)
    rng = np.random.default_rng(0)
    for _ in range(10):
        sp, nature = B.HYPS[int(rng.integers(B.N_H))]
        f = m.b.fork()
        mon = _team(f, 1)[int(rng.integers(6))]
        assert f.respec(1, mon.id, list(sp), nature)
        mon = next(x for x in _team(f, 1) if x.id == mon.id)
        base = D.species_entry(mon.species)["baseStats"]
        ours = D.calc_stats(base, sp, B._mult(nature), mon.level)
        assert tuple(np.asarray(ours, int).tolist()) == _six(mon.stats), (mon.species, sp, nature)


def test_respec_changes_only_the_copy_and_keeps_hp_fractions(teams):
    m = _match(teams)
    before = [(x.id, _six(x.evs), x.hp) for x in _team(m.b, 1)]
    copy = m.fork(seed=3, respec_for=0)
    assert [(x.id, _six(x.evs), x.hp) for x in _team(m.b, 1)] == before
    changed = [(a.id, _six(a.evs)) != (i, evs) for a, (i, evs, _) in zip(_team(copy.b, 1), before)]
    assert any(changed)
    for x in _team(copy.b, 1):
        assert x.hp == x.stats.hp  # full HP stays full
    assert [_six(x.evs) for x in _team(copy.b, 0)] == [_six(x.evs) for x in _team(m.b, 0)]  # our own: untouched


def test_respec_draws_from_the_belief(teams):
    """With a belief sure of one spread, every copy gets that spread."""
    m = _match(teams)
    t = sim.belief_of(m, 0)
    k = 5
    sp, nature = B.HYPS[k]
    for x in _team(m.b, 1):
        lw = np.full(B.N_H, -50.0)
        lw[k] = 0.0
        t.logw[B.base_species(x.species)] = lw
    for seed in range(3):
        copy = m.fork(seed=seed, respec_for=0)
        for x in _team(copy.b, 1):
            assert _six(x.evs) == tuple(pikapro_evs(p) for p in sp) and x.nature.lower() == nature


def pikapro_evs(sp):
    return 0 if sp == 0 else min(252, 4 + 8 * (sp - 1))


def test_belief_finds_the_true_spread():
    """Over heuristic games on the 11-in-everything pool, the true hypothesis (the last)
    gains weight on the opponents' Pokémon."""
    teams = sim.usable_teams(load_pool("data/teams_regmd.packed"))
    h = sim.make_agent("heuristic")
    trackers = []

    class Grab:  # the features, computed as a network player would; the trackers read along
        def __call__(self, i, m):
            for s in (0, 1):
                encode_battle(m.feeders[s].battle)
                trackers.append(sim.belief_of(m, s))

        def after(self):
            pass

    _, stats = sim.play([sim.Game(h, h, "h") for _ in range(8)], teams, concurrency=8, seed=2, fast=True, hook=Grab())
    assert stats.errors == 0
    true = B.N_H - 1
    gains = []
    for t in trackers[-40:]:
        for base, lw in t.logw.items():
            w = t.weights(base)
            p = B._w_prior(base)
            gains.append(w[true] / p[true])
    assert gains and np.mean(gains) > 1.5, np.mean(gains)


def test_damage_matches_the_engine_in_play(teams):
    """The calculator, with true stats, brackets the damage the engine deals: few
    hits fall outside the predicted range (the tracker counts them as `void`)."""
    h = sim.make_agent("heuristic")
    seen = []

    class Grab:
        def __call__(self, i, m):
            encode_battle(m.feeders[0].battle)
            seen.append(m)

        def after(self):
            pass

    sim.play([sim.Game(h, h, "h") for _ in range(8)], teams, concurrency=8, seed=4, fast=True, hook=Grab())
    t = sim.belief_of(seen[-1], 0)
    assert t.kinds["damage"][0] > 5 and t.kinds["damage"][1] <= 0.05 * t.kinds["damage"][0], t.kinds


def test_derived_features_are_bounded(teams):
    m = _match(teams)
    obs = sim.fast_obs(m, 0)
    assert obs["est_x"].shape == (12, B.EST_F) and obs["dmg_x"].shape == (12, 4, B.DMG_F)
    assert np.isfinite(obs["est_x"]).all() and np.isfinite(obs["dmg_x"]).all()
    assert (obs["dmg_x"] >= 0).all() and (obs["dmg_x"] <= 2.0).all()
    lo, mean, hi = obs["est_x"][6:].reshape(6, 6, 3).transpose(2, 0, 1)
    assert (lo <= mean + 1e-6).all() and (mean <= hi + 1e-6).all()
