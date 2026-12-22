"""Terastallization, in Scarlet/Violet (VGCBOT_GAME=sv).

The game is chosen when vgcbot is imported, so the checks run in a process of their own.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if __name__ != "__main__":
    pytest.importorskip("pikapro")


@pytest.mark.parametrize("check", ["parity", "belief", "damage", "ivs", "regulations", "stab", "play"])
def test_scarlet_violet(check):
    env = {**os.environ, "VGCBOT_GAME": "sv", "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'tests'}"}
    run = subprocess.run([sys.executable, __file__, check], env=env, capture_output=True, text=True, timeout=300)
    if "SKIP" in run.stdout:
        pytest.skip("pikapro without the vgcbot observation")
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-3000:]


def _teams(n=40):
    from vgcbot import sim
    from vgcbot.teams import load_pool

    # Not the Illusion and Transform users, which poke-env loses track of
    pool = [t for t in load_pool(ROOT / "data" / "teams_sv_regf.packed") if "Zoroark" not in t and "Ditto" not in t]
    return sim.usable_teams(pool[:n])


def _net(**kw):
    import torch

    from vgcbot import sim
    from vgcbot.batcher import InferenceBatcher
    from vgcbot.model import ModelConfig, build_model

    torch.manual_seed(1)
    return sim.make_agent("neural", InferenceBatcher(build_model(ModelConfig.small())), **kw)


def parity():
    """The engine-side observation, with the Tera types and the legal Tera actions, against the Python encoder."""
    from test_fast import Compare

    from vgcbot import sim

    class Tera(Compare):
        legal = used = 0

        def __call__(self, i, m):
            for s in (0, 1):
                if m.b.request_kind(s) != "wait":
                    obs = sim.fast_obs(m, s)
                    self.used += bool((obs["tera"] < 0).any())
                    self.legal += bool(obs["mask"][:, 87:].any())
            try:
                super().__call__(i, m)
            except ValueError as e:  # a foe's trapping ability shows only once a switch is refused
                assert "trapped" in str(e), e

    net, cmp = _net(), Tera()
    _, stats = sim.play([sim.Game(net, net, "self") for _ in range(16)], _teams(), concurrency=8, seed=4, hook=cmp)
    assert stats.errors == 0 and cmp.legal > 20 and cmp.used > 50, (cmp.legal, cmp.used)
    assert not cmp.choice_diff, cmp.choice_diff[:5]
    # poke-env misses Regenerator, boosts passed on, a Zamazenta without its shield
    for k, n in cmp.diff.items():
        assert n <= (0 if k in ("mask", "tera") else 0.08 * cmp.states), (k, n, cmp.states)


def belief():
    from test_belief_fast import compare_games

    r = compare_games(_teams(), 8, seed=2)
    assert r["decisions"] > 60 and not (r["est_bad"] or r["dmg_bad"] or r["alive_bad"] or r["kinds_bad"] or r["errors"]), r


def damage():
    """The calculator with the engine's damage in games where Pokémon Terastallize: few
    hits fall outside what it says is possible."""
    from vgcbot import sim
    from vgcbot.encoder import encode_battle

    seen = {}

    class Grab:
        def __call__(self, i, m):
            encode_battle(m.feeders[0].battle)
            seen[id(m)] = m

        def after(self):
            pass

    net = _net()
    sim.play([sim.Game(net, net, "self") for _ in range(24)], _teams(), concurrency=8, seed=4, hook=Grab())
    used = void = 0
    for m in seen.values():
        k = sim.belief_of(m, 0).kinds["damage"]
        used, void = used + k[0], void + k[1]
    # Protosynthesis, Quark Drive and the Ruin abilities are not in the calculator
    assert used > 60 and void <= 0.15 * used, (used, void)


def ivs():
    """Hidden IVs, any from 0 to 31 in every stat: every stat line a legal set can have is
    among the options, and the true one stays possible in play."""
    import numpy as np

    from vgcbot import belief as B
    from vgcbot import sim

    rng = np.random.default_rng(0)
    vals, a = B.option_stats("amoonguss"), B.all_possible()  # HP 114, Speed 30
    assert vals[0][a[0]].min() == 174 and vals[5][a[5]].min() == 31 and vals[5][a[5]].max() == 90
    for _ in range(3000):
        c, iv, ev, eff = int(rng.integers(6)), int(rng.integers(32)), 4 * int(rng.integers(64)), int(rng.integers(3))
        core = (2 * [114, 85, 70, 85, 80, 30][c] + iv + ev // 4) * 50 // 100
        assert (core + 60 if c == 0 else int((core + 5) * (9, 10, 11)[eff] // 10)) in vals[c][a[c]], (c, iv, ev, eff)

    seen = {}

    class Grab:
        def __call__(self, i, m):
            sim.fast_obs(m, 0)
            seen[id(m)] = m

        def after(self):
            pass

    net = _net()
    sim.play([sim.Game(net, net, "self") for _ in range(24)], _teams(), concurrency=8, seed=6, hook=Grab())
    kept = lost = 0
    for m in seen.values():
        t = sim.belief_of(m, 0)
        for mon in m.b.state().sides[1].team:
            base = B.base_species(mon.species)
            if base not in t.alive:
                continue
            vals, a = B.option_stats(mon.species), t.possible(base)
            for c, k in enumerate(("hp", "atk", "def", "spa", "spd", "spe")):
                ok = getattr(mon.stats, k) in vals[c][a[c]]
                kept, lost = kept + ok, lost + (not ok)
    assert kept > 300 and lost <= 0.02 * kept, (kept, lost)


def regulations():
    """A team meets one of its own regulation: with a restricted legendary (G) or without (F)."""
    from vgcbot import sim
    from vgcbot.teams import load_pool

    f, g = (load_pool(ROOT / "data" / f"teams_sv_reg{r}.packed") for r in "fg")
    assert {sim.restricted(t) for t in f} == {0} and {sim.restricted(t) for t in g} == {1}
    a = sim.make_agent("random")
    results, _ = sim.play([sim.Game(a, a) for _ in range(40)], sim.usable_teams(f[:30] + g[:30]), seed=2)
    kinds = [tuple(sim.restricted(t) for t in r.teams) for r in results]
    assert set(kinds) == {(0, 0), (1, 1)}, kinds


def stab():
    """Its own types keep the same-type bonus, the Tera type gets it, and both together double."""
    import numpy as np

    from vgcbot import damage as D

    def mult(tera, ability=""):
        f = D.Fighter("incineroar", (tera,) if tera else ("FIRE", "DARK"), np.ones((1, 6)), ability=ability, tera=tera)
        return [D._stab(t, f, tera) / 4096 for t in ("FIRE", "GRASS", "WATER")]

    assert mult("") == [1.5, 1, 1]
    assert mult("GRASS") == [1.5, 1.5, 1]
    assert mult("FIRE") == [2, 1, 1]
    assert mult("FIRE", "adaptability") == [2.25, 1, 1]


def play():
    """Training's own path: every Tera choice is accepted, and Pokémon do Terastallize."""
    from vgcbot import sim

    net = _net(record=True)
    results, stats = sim.play([sim.Game(net, net, "self") for _ in range(16)], _teams(), concurrency=8, seed=3, fast=True)
    assert len(results) == 16 and stats.errors == 0 and stats.rejected == 0
    steps = [s for e in net.player.take_episodes() for s in e["steps"] if s["kind"] == "turn"]
    assert any(max(s["a1"], s["a2"]) >= 87 for s in steps) and all("tera" in s["obs"] for s in steps)


if __name__ == "__main__":
    from vgcbot import fast

    print("SKIP") if not fast.available() else globals()[sys.argv[1]]()
