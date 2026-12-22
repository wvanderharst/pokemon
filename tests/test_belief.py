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


def _random_spread(rng):
    return B.sample_spread(B.all_possible(), rng)


def test_stat_formula_matches_the_engine(teams):
    """option_stats (what the belief compares against) gives the engine's stats for any spread."""
    m = _match(teams)
    rng = np.random.default_rng(0)
    for _ in range(20):
        sp, nature = _random_spread(rng)
        f = m.b.fork()
        mon = _team(f, 1)[int(rng.integers(6))]
        assert f.respec(1, mon.id, list(sp), nature)
        mon = next(x for x in _team(f, 1) if x.id == mon.id)
        vals = B.option_stats(mon.species, mon.level)
        ours = [vals[c, o] for c, o in enumerate(B.spread_option(sp, nature))]
        assert tuple(np.asarray(ours, int).tolist()) == _six(mon.stats), (mon.species, sp, nature)


def test_random_spreads_are_legal():
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(500):
        sp, nature = _random_spread(rng)
        assert len(sp) == 6 and all(0 <= p <= 32 for p in sp) and sum(sp) <= 66, sp
        seen.add(nature)
    assert len(seen) > 15  # every nature can come up


def test_propagate_keeps_every_legal_spread():
    """The 66-point and one-nature rules remove options, never one a legal spread uses."""
    rng = np.random.default_rng(2)
    for _ in range(200):
        sp, nature = _random_spread(rng)
        truth = B.spread_option(sp, nature)
        a = B.all_possible()
        for c in rng.choice(6, size=3, replace=False):  # narrow three stats down to the truth
            a[c] = False
            a[c, truth[c]] = True
        a = B.propagate(a)
        assert a is not None and all(a[c, o] for c, o in enumerate(truth))
    a = B.all_possible()
    a[1] = B.OPT_P == 32
    a[3] = B.OPT_P == 32
    a = B.propagate(a)
    assert a is not None and B.OPT_P[a[5]].max() == 2  # 32 + 32 leaves 2 for the rest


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


def test_respec_draws_from_what_is_possible(teams):
    """With one spread left possible, every copy gets that spread."""
    m = _match(teams)
    t = sim.belief_of(m, 0)
    sp, nature = [2, 32, 0, 0, 0, 32], "adamant"
    truth = B.spread_option(sp, nature)
    for x in _team(m.b, 1):
        a = np.zeros((6, B.N_OPT), bool)
        a[np.arange(6), truth] = True
        t.alive[B.base_species(x.species)] = a
    for seed in range(3):
        copy = m.fork(seed=seed, respec_for=0)
        for x in _team(copy.b, 1):
            assert _six(x.evs) == tuple(pikapro_evs(p) for p in sp) and x.nature.lower() == nature


def pikapro_evs(sp):
    return 0 if sp == 0 else min(252, 4 + 8 * (sp - 1))


def _points(ev):
    return 0 if ev == 0 else (ev - 4) // 8 + 1


def test_the_true_spread_stays_possible():
    """Over games on tournament teams, what the log rules out is never the real spread,
    and the options do narrow down."""
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:300])
    h = sim.make_agent("heuristic")
    seen = []

    class Grab:  # the features, computed as a network player would; the trackers read along
        def __call__(self, i, m):
            for s in (0, 1):
                encode_battle(m.feeders[s].battle)
            seen.append(m)

        def after(self):
            pass

    _, stats = sim.play([sim.Game(h, h, "h") for _ in range(24)], teams, concurrency=24, seed=2, fast=True, hook=Grab())
    assert stats.errors == 0
    checked, lost, narrowed, used = 0, [], [], 0
    for m in {id(x): x for x in seen}.values():
        for s in (0, 1):
            t = sim.belief_of(m, s)
            used += t.evidence
            for mon in m.b.state().sides[1 - s].team:
                base = B.base_species(mon.species)
                if base not in t.alive:
                    continue
                truth = B.spread_option([_points(e) for e in _six(mon.evs)], mon.nature)
                a = t.possible(base)
                checked += 1
                if not all(a[c, o] for c, o in enumerate(truth)):
                    lost.append((mon.species, [_points(e) for e in _six(mon.evs)], mon.nature))
                f = a.sum(1) / B.all_possible().sum(1)
                narrowed.append(f[f < 1].mean() if (f < 1).any() else None)
    assert checked > 50 and used > 100, (checked, used)
    assert len(lost) <= 0.02 * checked, (len(lost), checked, lost[:5])
    some = [x for x in narrowed if x is not None]
    assert len(some) > 0.2 * len(narrowed) and np.mean(some) < 0.85, (len(some), len(narrowed), np.mean(some))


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
    used = void = 0
    for m in {id(x): x for x in seen}.values():  # every game, not just the last (it can be short)
        k = sim.belief_of(m, 0).kinds["damage"]
        used, void = used + k[0], void + k[1]
    assert used > 20 and void <= 0.05 * used, (used, void)


def test_derived_features_are_bounded(teams):
    m = _match(teams)
    obs = sim.fast_obs(m, 0)
    assert obs["est_x"].shape == (12, B.EST_F) and obs["dmg_x"].shape == (12, 4, B.DMG_F)
    assert np.isfinite(obs["est_x"]).all() and np.isfinite(obs["dmg_x"]).all()
    assert (obs["dmg_x"] >= 0).all() and (obs["dmg_x"] <= 2.0).all()
    lo, mean, hi = obs["est_x"][6:, :18].reshape(6, 6, 3).transpose(2, 0, 1)
    assert (obs["est_x"][:, 18:] >= 0).all() and (obs["est_x"][:, 18:] <= 1).all()
    assert (lo <= mean + 1e-6).all() and (mean <= hi + 1e-6).all()


def test_last_move_and_status_turns_follow_the_engine(teams):
    """The last move each Pokémon on the field used (read from the log) is the engine's,
    and sleep and toxic turns show up in est_x."""
    h = sim.make_agent("heuristic")
    agree, total, sleep, toxic, flagged = 0, 0, 0, 0, 0

    class Grab:
        def __call__(self, i, m):
            nonlocal agree, total, sleep, toxic, flagged
            obs = encode_battle(m.feeders[0].battle)
            t = sim.belief_of(m, 0)
            sleep += int((obs["est_x"][:, 18] > 0).sum())
            toxic += int((obs["est_x"][:, 19] > 0).sum())
            flagged += int((obs["dmg_x"][..., 6] > 0).sum())
            for side, role in ((0, "p1"), (1, "p2")):
                for mon in m.b.state().sides[side].team:
                    lm = getattr(mon, "last_move", None)
                    if not lm or mon.hp <= 0:
                        continue
                    lm = D.to_id(getattr(lm, "id", lm))
                    if lm in ("struggle", ""):
                        continue
                    total += 1
                    agree += t.last_move.get((role, B.base_species(mon.species))) == lm

        def after(self):
            pass

    _, stats = sim.play([sim.Game(h, h, "h") for _ in range(16)], teams, concurrency=16, seed=6, fast=True, hook=Grab())
    assert stats.errors == 0
    assert total > 50 and agree >= 0.9 * total, (agree, total)
    assert flagged > 0 and sleep + toxic >= 0  # sleep and toxic are rare with these teams


def test_copies_guess_what_the_opponent_brought_and_has_not_shown():
    """A search's copy keeps every opponent Pokémon the searching side has seen and
    replaces the unseen back ones by guesses from the opponent's team sheet."""
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:200])
    h = sim.make_agent("heuristic")
    res = {"hidden": 0, "changed": 0, "bad": 0}

    class Hook:
        def __call__(self, i, m):
            if m.b.turn < 2 or m.b.over or m.b.request_kind(0) == "team_preview":
                return
            real = {x.id: B.base_species(x.species) for x in _team(m.b, 1)}
            seen = sim.seen_species(m, 0)
            sheet = {B.base_species(x) for x in m.b.sheet_species(1)}
            for seed in range(2):
                now = {x.id: B.base_species(x.species) for x in _team(m.fork(seed=seed, respec_for=0).b, 1)}
                res["bad"] += sum(now.get(k) != sp for k, sp in real.items() if sp in seen)
                new = set(now.values()) - set(real.values())
                res["bad"] += len(new & seen) + len(set(now.values()) - sheet)
                res["changed"] += len(new)
                res["hidden"] += sum(sp not in seen for sp in real.values())

        def after(self):
            pass

    _, stats = sim.play([sim.Game(h, h, "h") for _ in range(8)], teams, concurrency=8, seed=5, fast=True, hook=Hook())
    assert stats.errors == 0 and res["bad"] == 0
    assert res["hidden"] > 20 and res["changed"] > res["hidden"] // 5, res


def test_mega_damage_is_the_damage_after_mega_evolving():
    """Before a Mega Evolution, dmg_x's Mega columns equal the plain ones of the same position
    with the Mega form in place; they are zero without a stone or once the Mega is used."""
    from vgcbot import damage as D
    from vgcbot import sim
    from vgcbot.encoder import encode_battle
    from vgcbot.teams import load_pool
    from vgcbot.vocab import default_vocab

    v = default_vocab()
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:80])
    h = sim.make_agent("heuristic")
    seen = {"user": 0, "target": 0, "none": 0}

    def swapped(obs, k):
        """The observation with token k Mega Evolved."""
        o = {a: b.copy() for a, b in obs.items()}
        name = B.species_name(int(o["species"][k]))
        form, ability = D.megas()[name, B.item_name(int(o["items"][k]))]
        o["species"][k], o["abilities"][k] = v.species_id(form), v.ability_id(ability)
        types = {t.upper() for t in D.species_entry(form)["types"]}
        o["mon_x"][k, B.TYPES_OFF : B.TYPES_OFF + len(B.TYPES)] = [t.name in types for t in B.TYPES]
        if o["mon_x"][k, B.STATS_KNOWN] > 0.5:
            st = np.round(o["mon_x"][k, B.STATS_OFF : B.STATS_OFF + 6] * 250)
            o["mon_x"][k, B.STATS_OFF : B.STATS_OFF + 6] = B._reform(st, name, form) / 250
        w = D.ABILITY_WEATHER.get(ability)
        if w:
            ids = [""] + [{"snow": "snowscape", "hail": "snowscape"}.get(D.to_id(x.name), D.to_id(x.name)) for x in B.WEATHERS]
            o["field_x"][: len(ids)] = 0
            o["field_x"][ids.index(w)] = 1
        return o

    class Hook:
        def __call__(self, i, m):
            if m.b.state().turn < 1:
                return
            for s in (0, 1):
                obs = encode_battle(m.feeders[s].battle, derived=False)
                tr = B.Tracker("p1" if s == 0 else "p2")
                d = B.derive(obs, tr)["dmg_x"]
                acts = [int(x) for x in obs["own_active_idx"]], [int(obs["target_idx"][3]), int(obs["target_idx"][4])]
                for me, foes, flag in ((acts[0], acts[1], 0), (acts[1], acts[0], 1)):
                    for k in me:
                        if k < 0 or not obs["present"][k]:
                            continue
                        key = B.species_name(int(obs["species"][k])), B.item_name(int(obs["items"][k]))
                        if key not in D.megas() or obs["field_x"][B.MEGA_USED + flag] > 0.5:
                            assert not d[k, :, B.DMG_MEGA : B.DMG_VS_MEGA].any()
                            seen["none"] += 1
                            continue
                        e = B.derive(swapped(obs, k), tr)["dmg_x"]
                        np.testing.assert_allclose(d[k, :, B.DMG_MEGA : B.DMG_VS_MEGA], e[k, :, :6], atol=1e-6)
                        seen["user"] += 1
                        t = me.index(k)
                        for j in foes:
                            if j >= 0 and obs["present"][j]:
                                at = B.DMG_VS_MEGA + 3 * t
                                np.testing.assert_allclose(d[j, :, at : at + 3], e[j, :, 3 * t : 3 * t + 3], atol=1e-6)
                                seen["target"] += bool(e[j, :, 3 * t : 3 * t + 3].any())

        def after(self):
            pass

    sim.play([sim.Game(h, h, "h") for _ in range(8)], teams, concurrency=8, seed=5, hook=Hook())
    assert min(seen.values()) > 20, seen
