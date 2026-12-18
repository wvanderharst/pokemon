"""Looking ahead while playing (vgcbot/search.py)."""

import numpy as np
import pytest
import torch

pikapro = pytest.importorskip("pikapro")

from vgcbot import search, sim  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.branch import legal_turn  # noqa: E402
from vgcbot.encoder import encode_battle  # noqa: E402
from vgcbot.model import ModelConfig, build_model  # noqa: E402
from vgcbot.teams import DATA_DIR, load_pool  # noqa: E402


@pytest.fixture(scope="module")
def teams():
    return sim.usable_teams(load_pool(DATA_DIR / "teams_tournament.packed")[:30])


def _turn_obs(teams, n=6):
    h = sim.make_agent("heuristic")
    out = []
    m = sim._Match(sim.Game(h, h), 0, teams[:2], 4, sim.SimStats())
    while len(out) < n and not m.over:
        for s in (0, 1):
            f = m.feeders[s]
            if f.pending is not None and not f.battle.teampreview and not any(f.battle.force_switch):
                out.append(encode_battle(f.battle))
        for s in (0, 1):
            f = m.feeders[s]
            if f.pending is not None and not m.over:
                m.submit(s, f.decide(), neural=False)
        if not m.over and not m.resolved:
            m.unstick()
        m.advance()
    return out


def test_expand_gives_legal_candidates_greedy_first(teams):
    torch.manual_seed(0)
    model = build_model(ModelConfig.small())
    bt = InferenceBatcher(model, greedy=True)
    obs = _turn_obs(teams)
    rows = search.expand(bt, obs, 4)
    greedy = bt.act_batch(obs)
    for o, (cands, prior, v), (g1, g2, _, _) in zip(obs, rows, greedy):
        assert 1 <= len(cands) <= 4 and len(set(cands)) == len(cands)
        assert all(legal_turn(o, a1, a2) for a1, a2 in cands)
        assert cands[0] == (g1, g2)
        assert np.isclose(prior.sum(), 1.0) and 0.0 <= v <= 1.0


@pytest.mark.parametrize("mode", ["lookahead", "mcts"])
def test_search_plays_whole_games(teams, mode):
    torch.manual_seed(0)
    a = sim.make_agent("neural", InferenceBatcher(build_model(ModelConfig.small()), greedy=True), name="a")
    b = sim.make_agent("neural", InferenceBatcher(build_model(ModelConfig.small()), greedy=True), name="b")
    if mode == "mcts":
        look = search.MCTS([a], simulations=6, candidates=3, seed=1)
    else:
        look = search.Lookahead([a], candidates=3, playouts=2, horizon=1, seed=1)
    results, stats = sim.play([sim.Game(a, b, "x") for _ in range(4)], teams, concurrency=4, seed=2, hook=look)
    assert len(results) == 4 and all(r.error is None for r in results)
    assert stats.fallbacks == 0
    assert look.decisions > 0 and len(look.log) == look.decisions
    rep = search.change_report(look.log)
    assert rep["decisions"] == look.decisions and rep["slots"] >= rep["slots_changed"]
    if mode == "mcts":
        assert look.errors == 0 and look.depths and max(look.depths) <= look.max_depth


def test_describe_names_moves():
    obs = {"own_active_idx": np.array([0, 1]), "moves": np.zeros((12, 4), np.int64)}
    from vgcbot.vocab import Vocab

    v = Vocab.load()
    obs["moves"][0] = [v.move_id("protect"), v.move_id("fakeout"), 0, 0]
    assert search.describe(obs, 0, 0) == "pass"
    assert search.describe(obs, 3, 0) == "switch"
    assert search.describe(obs, 7 + 5 * 1 + 3, 0) == "fakeout"
    assert search.describe(obs, 7 + 20 + 0 + 2, 0) == "protect+mega"


def test_heuristic_check_reports_with_and_without_search():
    from vgcbot import sim
    from vgcbot.model import ModelConfig, build_model
    from vgcbot.teams import DATA_DIR, load_pool
    from vgcbot.train_ppo import heuristic_check

    torch.manual_seed(0)
    teams = sim.usable_teams(load_pool(DATA_DIR / "teams_meta.packed")[:20])
    out = heuristic_check(build_model(ModelConfig.small()), teams, 4, 1)
    assert out["games"] == 4 and 0.0 <= out["win_rate"] <= 1.0
    assert out["search"]["games"] == 4 and 0.0 <= out["search"]["win_rate"] <= 1.0
    assert "search" not in heuristic_check(build_model(ModelConfig.small()), teams, 2, 1, search=False)
