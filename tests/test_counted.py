"""Counting chance in search: the engine's fate, the faint chances, the search hook."""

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


def test_counted_search_plays_games(teams):
    a = sim._agent_from_spec("ckpt:checkpoints/base.pt", "cpu", greedy=True) if _has_base() else None
    if a is None:
        pytest.skip("no checkpoints/base.pt")
    h = sim.make_agent("heuristic")
    look = counted.CountedLookahead([a], candidates=2, opponent_options=3, seed=1)
    _, stats = sim.play([sim.Game(a, h, "c") for _ in range(4)], teams, concurrency=4, seed=3, hook=look)
    assert stats.errors == 0 and look.decisions > 0 and look.copies >= look.decisions


def _has_base():
    from pathlib import Path

    return Path("checkpoints/base.pt").exists()
