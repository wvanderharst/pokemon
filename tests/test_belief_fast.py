"""The belief in Rust (rust/vgcbot_belief.rs) against the Python reference (vgcbot.belief.Tracker):
the same log read, the same options ruled out, the same features, game by game."""

import numpy as np
import pytest

from vgcbot import belief as B

pikapro = pytest.importorskip("pikapro")

from vgcbot import fast, sim  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402

pytestmark = pytest.mark.skipif(not (fast.available() and B.fast_available()),
                                reason="pikapro without the vgcbot observation or belief")


def compare_games(teams, n_games: int, seed: int, tol: float = 1e-6) -> dict:
    """Plays heuristic games; at every decision both trackers read the same log and derive
    from the same observation. Returns counts; asserts nothing."""
    h = sim.make_agent("heuristic")
    pairs: dict = {}
    out = {"decisions": 0, "est_bad": 0, "dmg_bad": 0, "alive_bad": 0, "kinds_bad": 0, "max_err": 0.0,
           "evidence_py": 0, "evidence_rs": 0, "examples": []}

    class Hook:
        def __call__(self, i, m):
            for s in (0, 1):
                key = (id(m), s)
                role = "p1" if s == 0 else "p2"
                if key not in pairs:
                    pairs[key] = (B.Tracker(role), B.FastTracker(role))
                py, rs = pairs[key]
                lines = m.b.log(role, 0)
                py.update(lines)
                rs.inner.update_battle(m.b)
                obs = fast.observe(m.b, s)
                a = B.derive(obs, py)
                b = B.derive(obs, rs)
                out["decisions"] += 1
                e1 = float(np.abs(a["est_x"] - b["est_x"]).max())
                e2 = float(np.abs(a["dmg_x"] - b["dmg_x"]).max())
                out["max_err"] = max(out["max_err"], e1, e2)
                if e1 > tol:
                    out["est_bad"] += 1
                if e2 > tol:
                    out["dmg_bad"] += 1
                    if len(out["examples"]) < 5:
                        k, sl, f = np.unravel_index(np.abs(a["dmg_x"] - b["dmg_x"]).argmax(), a["dmg_x"].shape)
                        out["examples"].append((int(k), int(sl), int(f), float(a["dmg_x"][k, sl, f]),
                                                float(b["dmg_x"][k, sl, f])))
                bases = set(py.alive) | set(rs.alive.keys())
                if any(not np.array_equal(py.possible(x), rs.possible(x)) for x in bases):
                    out["alive_bad"] += 1
                if py.kinds != rs.kinds:
                    out["kinds_bad"] += 1

        def after(self):
            pass

    _, stats = sim.play([sim.Game(h, h, "h") for _ in range(n_games)], teams, concurrency=n_games, seed=seed,
                        fast=True, hook=Hook())
    for py, rs in pairs.values():
        out["evidence_py"] += py.evidence
        out["evidence_rs"] += rs.evidence
    out["errors"] = stats.errors
    return out


def test_rust_belief_matches_python():
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:200])
    r = compare_games(teams, 12, seed=7)
    assert r["errors"] == 0 and r["decisions"] > 100, r
    assert r["evidence_py"] > 50, r
    assert r["est_bad"] == r["dmg_bad"] == r["alive_bad"] == r["kinds_bad"] == 0, r
    assert r["evidence_rs"] == r["evidence_py"], r


def test_fast_tracker_copies_are_independent():
    teams = sim.usable_teams(load_pool()[:20])
    h = sim.make_agent("heuristic")
    m = sim._Match(sim.Game(h, h, "x"), 0, [teams[0], teams[1]], 3, sim.SimStats(), fast=True)
    t = B.engine_tracker(m.trackers, m.b, 0)
    assert isinstance(t, B.FastTracker)
    c = t.copy()
    a = np.zeros((6, B.N_OPT), bool)
    a[:, B.MID] = True
    c.alive["incineroar"] = a
    assert "incineroar" in c.alive and "incineroar" not in t.alive
    assert c.possible("incineroar").sum() == 6 and t.possible("incineroar").sum() == B.all_possible().sum()
