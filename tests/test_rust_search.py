"""The counted and preview searches in Rust (rust/vgcbot_search.rs) against the Python ones:
the same options, the same copies, the same table of win chances."""

import numpy as np
import pytest
import torch

pikapro = pytest.importorskip("pikapro")

from vgcbot import counted, sim  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.model import ModelConfig, build_model  # noqa: E402
from vgcbot.preview_search import PreviewSearch  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402

pytestmark = pytest.mark.skipif(not counted.available(), reason="pikapro without the search in Rust")


@pytest.fixture(scope="module")
def teams():
    # Under Illusion poke-env and the engine disagree on whether one's own Zoroark was seen.
    pool = [t for t in load_pool("data/teams_tournament.packed")[:120] if "Zoroark" not in t]
    return sim.usable_teams(pool)


def _agent():
    torch.manual_seed(0)
    model = build_model(ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)).eval()
    return sim.make_agent("neural", InferenceBatcher(model, greedy=True))


def _compare(teams, monkeypatch, opts, n, seed):
    # a poke-env copy still shows the opponent the request it got before its stats were redrawn
    monkeypatch.setattr(sim, "respec_opponents", lambda *a, **k: None)
    a, h = _agent(), sim.make_agent("heuristic")
    out = {"turn": [], "preview": []}

    class Hook:
        def __call__(self, i, m):
            for s in (0, 1):
                if m.feeders[s].pending is None:
                    continue
                sim.fast_obs(m, s)
                kind = m.b.request_kind(s)
                if s == i % 2 and kind == "move" and len(out["turn"]) < n:
                    pair = []
                    for rust in (False, True):
                        c = counted.Counted(a.batcher, seed=7, rust=rust, threads=2, **opts)
                        node = c.node(m, s, a)
                        c.search([node])
                        pair.append((node, c.copies))
                    out["turn"].append(pair)
                elif s == i % 2 and kind == "team_preview":
                    pair = []
                    for rust in (False, True):
                        ps = PreviewSearch(a.batcher, candidates=3, opponent_options=3, seed=5, rust=rust, threads=2)
                        node = ps.node(m, s, a)
                        pair.append((node, ps.search([node])))
                    out["preview"].append(pair)

        def after(self):
            pass

    _, stats = sim.play([sim.Game(h, h)] * 4, teams, concurrency=4, seed=seed, hook=Hook())
    assert stats.errors == 0
    return out


def test_same_tables(teams, monkeypatch):
    opts = dict(candidates=4, opponent_options=4, robust=counted.Robust())
    r = _compare(teams, monkeypatch, opts, 16, seed=11)
    assert len(r["turn"]) == 16 and len(r["preview"]) == 4
    outcomes = 0
    for (x, cx), (y, cy) in r["turn"]:
        # an untrained network has ties, and rounding decides their order
        theirs = [c for c, _ in x.opp], [c for c, _ in y.opp]
        assert sorted(x.cands) == sorted(y.cands) and sorted(theirs[0]) == sorted(theirs[1])
        row, col = [y.cands.index(a) for a in x.cands], [theirs[1].index(a) for a in theirs[0]]
        assert np.allclose(x.table, y.table[np.ix_(row, col)], atol=1e-4)
        assert np.allclose(x.scores, np.array(y.scores)[row], atol=1e-4)
        assert cx == cy
        outcomes += cx - x.table.size
    assert outcomes > 20  # knockout chances asked for copies of their own
    for (x, bx), (y, by) in r["preview"]:
        assert x.cands == y.cands and bx == by and np.allclose(x.table, y.table, atol=1e-4)


def test_same_scores_two_turns_deep(teams, monkeypatch):
    opts = dict(candidates=2, opponent_options=2, candidates2=2, opponent_options2=2, depth=2)
    for (x, cx), (y, cy) in _compare(teams, monkeypatch, opts, 6, seed=12)["turn"]:
        assert x.cands == y.cands and cx == cy and np.allclose(x.scores, y.scores, atol=1e-4)


def test_threads_change_nothing(teams):
    a = _agent()
    m = sim._Match(sim.Game(a, a), 0, teams[:2], 3, sim.SimStats(), fast=True)
    out = []
    for threads in (1, 4):
        ps = PreviewSearch(a.batcher, candidates=4, opponent_options=4, seed=5, threads=threads)
        n = ps.node(m, 0, a)
        ps.search([n])
        out.append(n.table)
    assert np.array_equal(out[0], out[1])


def test_regret_matching_is_the_same(monkeypatch):
    p = np.random.default_rng(0).random((6, 5))
    x, y = counted.regret_matching(p, 500)
    monkeypatch.setattr(counted, "available", lambda: False)
    x2, y2 = counted.regret_matching(p, 500)
    assert np.allclose(x, x2) and np.allclose(y, y2)


def test_search_plays_without_poke_env(teams):
    a = _agent()
    look = counted.CountedLookahead([a], candidates=2, opponent_options=3, seed=1, robust=counted.Robust(),
                                    preview=dict(candidates=2, opponent_options=2))
    fast = []

    class Hook:
        fast = look.fast

        def __call__(self, i, m):
            fast.append(m.fast[i % 2])
            look(i, m)

        after = staticmethod(look.after)

    _, stats = sim.play([sim.Game(a, sim.make_agent("heuristic"))] * 4, teams, concurrency=4, seed=3, hook=Hook())
    assert all(fast) and stats.errors == 0 and stats.rejected == 0
    assert look.decisions > 0 and look.previews == 4 and look.changed > 0
