"""Counting chance in search: the engine's fate, the faint chances, the search hook."""

import random

import numpy as np
import pytest

pikapro = pytest.importorskip("pikapro")

from vgcbot import counted, sim  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(pikapro.Battle, "set_fate"), reason="pikapro without set_fate")


@pytest.fixture(scope="module")
def teams():
    return sim.usable_teams(load_pool("data/teams_tournament.packed")[:60])


def _hits_with_fate(teams, outcome, n=12):
    """Plays `n` default turns per game under a fate; every hit a move deals to p2 (not
    recoil, weather, ...): (fainted, saved by an item or ability)."""
    out = []
    for g in range(6):
        b = pikapro.Battle(sim.FORMAT, [teams[2 * g], teams[2 * g + 1]], seed=g, players=list(sim.ROLES))
        b.submit(0, "default")
        b.submit(1, "default")
        for _ in range(n):
            if b.over:
                break
            b.set_fate(outcome)
            n0 = b.event_count
            for s in (0, 1):
                if b.request_kind(s) != "wait":
                    b.submit(s, "default")
            lines = b.log("p1", n0)
            for i, line in enumerate(lines):
                p = line.split("|")
                if p[1:2] == ["-damage"] and p[2].startswith("p2") and "[from]" not in line:
                    around = "".join(lines[max(0, i - 1) : i + 3])
                    saved = any(x in around for x in ("Focus Sash", "Sturdy", "Endure", "Disguise"))
                    out.append((p[3].startswith("0"), saved))
    return out


def test_fate_knocks_out_what_it_hits(teams):
    hits = _hits_with_fate(teams, [[0] * 6, [1] * 6])
    assert len(hits) > 10
    assert all(fainted or saved for fainted, saved in hits), hits


def test_fate_keeps_alive_what_it_hits(teams):
    hits = _hits_with_fate(teams, [[0] * 6, [2] * 6])
    assert len(hits) > 10
    assert not any(fainted for fainted, _ in hits), hits


def test_regret_matching_solves_games():
    x, y = counted.regret_matching(np.array([[0.5, 0, 1], [1, 0.5, 0], [0, 1, 0.5]]))  # rock, paper, scissors
    assert np.allclose(x, 1 / 3, atol=0.02) and np.allclose(y, 1 / 3, atol=0.02)
    x, y = counted.regret_matching(np.array([[0.9, 0.2], [0.4, 0.6]]))  # worked out by hand: value 46/90
    assert np.allclose(x, [2 / 9, 7 / 9], atol=0.02) and np.allclose(y, [4 / 9, 5 / 9], atol=0.02)
    p = np.random.default_rng(0).random((5, 6, 4))  # many at once: nobody gains by changing
    x, y = counted.regret_matching(p)
    v = np.einsum("nrc,nr,nc->n", p, x, y)
    assert (np.einsum("nrc,nc->nr", p, y).max(1) - v).max() < 0.01
    assert (v - np.einsum("nrc,nr->nc", p, x).min(1)).max() < 0.01


def test_robust_choice_weighs_the_worst_plausible_reply():
    rng = random.Random(0)
    p = np.array([[0.6, 0.6, 0.6], [0.9, 0.2, 0.9], [0.75, 0.75, 0.0]])
    prior = np.array([0.6, 0.35, 0.05])  # the third reply is too unlikely to count as plausible
    u, x = counted.robust_scores(p, prior, counted.Robust(reply="prior"))
    assert np.allclose(u, [0.6, 0.5 * (0.9 * 0.65 + 0.2 * 0.35) + 0.1, 0.5 * 0.75 * 0.95 + 0.375])
    assert counted.robust_choice(u, x, counted.Robust(window=0), rng) == 2
    assert counted.robust_choice(np.array([0.6, 0.64]), np.array([0.5, 0.5]), counted.Robust(), rng) == 0  # the margin
    got = {counted.robust_choice(np.array([0.5, 0.6, 0.59]), np.array([0, 0.5, 0.5]), counted.Robust(), rng) for _ in range(60)}
    assert got == {1, 2}
    # A lost position: all scores close, but the network rules out the third option.
    lost = (np.array([0.02, 0.03, 0.025]), np.array([0.3, 0.3, 0.4]), counted.Robust(), rng, np.array([0.9, 0.0998, 0.0002]))
    assert {counted.robust_choice(*lost) for _ in range(200)} == {0, 1}


@pytest.mark.parametrize("robust", [None, counted.Robust()])
def test_counted_search_plays_games(teams, robust):
    a = sim._agent_from_spec("ckpt:checkpoints/base.pt", "cpu", greedy=True) if _has_base() else None
    if a is None:
        pytest.skip("no checkpoints/base.pt")
    h = sim.make_agent("heuristic")
    look = counted.CountedLookahead([a], candidates=2, opponent_options=3, seed=1, robust=robust)
    _, stats = sim.play([sim.Game(a, h, "c") for _ in range(4)], teams, concurrency=4, seed=3, hook=look)
    assert stats.errors == 0 and look.decisions > 0 and look.copies >= look.decisions


def _has_base():
    from pathlib import Path

    return Path("checkpoints/base.pt").exists()
