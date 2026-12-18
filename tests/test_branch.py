"""Branching a battle (vgcbot/branch.py), and the loss that trains on it (train_ppo)."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pikapro = pytest.importorskip("pikapro")

from vgcbot import branch, sim  # noqa: E402
from vgcbot.actions import N_ACTIONS, move_action  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.model import ModelConfig, build_model  # noqa: E402
from vgcbot.teams import DATA_DIR, load_pool  # noqa: E402
from vgcbot.train_ppo import branch_targets, branch_update  # noqa: E402


@pytest.fixture(scope="module")
def teams():
    return sim.usable_teams(load_pool(DATA_DIR / "teams_meta.packed")[:40])


def _step(m):
    for s in (0, 1):
        f = m.feeders[s]
        if f.pending is not None and not m.over:
            m.submit(s, f.decide(), neural=False)
    if not m.over and not m.resolved:
        m.unstick()
    m.advance()


def test_fork_replays_the_same_battle_and_is_separate(teams):
    h = sim.make_agent("heuristic")
    m = sim._Match(sim.Game(h, h), 0, teams[:2], 7, sim.SimStats())
    for _ in range(3):
        _step(m)
    c = m.fork()
    assert c.b is not m.b and c.feeders[0].battle is not m.feeders[0].battle
    assert c.feeders[0].battle.battle_tag != m.feeders[0].battle.battle_tag
    assert c.feeders[0].player is m.feeders[0].player
    for i in range(80):  # without a seed the copy has the same future
        if m.over:
            break
        random.seed(i)
        _step(m)
        random.seed(i)
        _step(c)
    assert m.over and c.over and m.b.winner == c.b.winner and m.b.turn == c.b.turn
    state = lambda x: [(p.species, p.current_hp, p.status) for p in x.feeders[1].battle.team.values()]  # noqa: E731
    assert state(m) == state(c)


def test_seeded_forks_differ(teams):
    h = sim.make_agent("heuristic")
    m = sim._Match(sim.Game(h, h), 0, teams[2:4], 3, sim.SimStats())
    for _ in range(2):
        _step(m)
    ends = set()
    for k in range(8):
        c = m.fork(seed=k)
        while not c.over:
            _step(c)
        ends.add((c.b.winner, c.b.turn, tuple(p.current_hp for p in c.feeders[0].battle.team.values())))
    assert len(ends) > 1
    assert not m.over  # the original is untouched


def test_restrict_keeps_only_one_move():
    obs = {"mask": np.ones((2, N_ACTIONS), bool)}
    r = branch.restrict(obs, 1, 2)
    assert r["mask"][0].all()
    allowed = set(np.flatnonzero(r["mask"][1]))
    assert allowed == {move_action(2, t - 2, g) for g in range(5) for t in range(5)}
    assert obs["mask"].all()  # the original is not changed


def test_branch_points_options_and_records(teams):
    torch.manual_seed(0)
    model = build_model(ModelConfig.small())
    learner = sim.make_agent("neural", InferenceBatcher(model), record=True, name="learner")
    heur = sim.make_agent("heuristic")
    support = branch.Support()
    br = branch.Brancher([learner], frac=1.0, p_turn=1.0, max_turns=1, support=support, seed=0)
    games = [sim.Game(learner, learner, "self") for _ in range(6)] + [sim.Game(learner, heur, "heuristic") for _ in range(6)]
    results, _ = sim.play(games, teams, concurrency=12, seed=5, hook=br)
    assert all(r.error is None for r in results)
    episodes = learner.player.take_episodes()
    n_steps = sum(len(e["steps"]) for e in episodes)
    points = br.take()
    assert points and {p.kind for p in points} == {"preview", "turn"}
    for p in points:
        assert not p.match.over and p.match.agents[p.side].batcher is learner.batcher
        assert not p.match.agents[p.side].player.record  # branches leave no training data
    branch.choose_options(points, 3, support, seed=1)
    for p in points:
        assert 2 <= len(p.options) <= 3 and p.options[0].label == "policy"
        assert len({o.key() for o in p.options}) == len(p.options)
        for o in p.options:
            if p.kind == "turn":
                assert branch.legal_turn(p.obs, o.a1, o.a2)
            else:
                assert len(set(o.picks)) == 4 and all(p.obs["preview_mask"][i] for i in o.picks)
    for horizon in (2, None):
        for p in points:
            p.values = [[] for _ in p.options]
        stats = branch.run_points(points, playouts=2, horizon=horizon, preview_horizon=horizon and 3,
                                  concurrency=64, seed=2)
        # a refused forced choice would be an error; the policy's later choices are retried as in sim.play
        assert stats.errors == 0 and stats.fallbacks == 0
        for p in points:
            assert all(len(v) == 2 and all(0.0 <= x <= 1.0 for x in v) for v in p.values)
            if horizon is None:
                assert all(x in (0.0, 0.5, 1.0) for v in p.values for x in v)
    recs = branch.records(points)
    assert len(recs) == len(points)
    assert sum(len(e["steps"]) for e in learner.player.take_episodes()) == 0 and n_steps > 0
    summ = branch.summary(recs)
    assert summ and all(-1.0 <= d["mean"] <= 1.0 for d in summ.values())


def _turn_records(model, n=8):
    """Made-up points: two legal options per turn, the second one better."""
    rng = np.random.default_rng(0)
    pool = load_pool()[:10]
    h = sim.make_agent("heuristic")
    recs = []
    m = sim._Match(sim.Game(h, h), 0, pool[:2], 1, sim.SimStats())
    while len(recs) < n and not m.over:
        f = m.feeders[0]
        if f.pending is not None and not f.battle.teampreview and not any(f.battle.force_switch):
            from vgcbot.encoder import encode_battle

            obs = encode_battle(f.battle)
            legal1 = np.flatnonzero(obs["mask"][0])
            if len(legal1) >= 2:
                a1 = rng.choice(legal1, 2, replace=False)
                a2 = [np.flatnonzero(branch.joint_mask_np(obs["mask"][1], x))[0] for x in a1]
                recs.append({"kind": "turn", "obs": obs, "labels": ["policy", "x"], "q": np.array([0.4, 0.6], np.float32),
                             "n": np.array([2, 2]), "a1": a1.astype(np.int64), "a2": np.array(a2, np.int64)})
        _step(m)
    return recs


def test_branch_loss_moves_towards_the_better_option():
    torch.manual_seed(0)
    model = build_model(ModelConfig.small())
    recs = _turn_records(model)
    assert recs
    args = SimpleNamespace(minibatch=64, branch_temp=0.1, branch_clip=3.0, branch_coef=1.0, branch_epochs=1, max_grad_norm=1.0)
    targets = branch_targets(model, recs, args, "cpu")
    t = targets[0]
    assert t["kind"] == "turn" and np.allclose(t["target"].sum(1), 1.0)
    from vgcbot.train_ppo import _option_logp

    def share():  # per point, the better option's share of the two under the current policy
        with torch.no_grad():
            lp = _option_logp(model, t, np.arange(int(t["idx"].max()) + 1), "cpu").numpy()[t["idx"]]
        p = np.exp(lp - lp.max(1, keepdims=True))
        return p[:, 1] / p.sum(1)

    before = share()
    assert (t["target"][:, 1] > before).all()  # the target favours it more than the policy does
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(5):
        stats = branch_update(model, opt, branch_targets(model, recs, args, "cpu"), args, "cpu")
    assert share().mean() > before.mean()
    assert "branch_turn/kl" in stats and stats["branch_turn/points"] == len(recs)


def test_equal_options_leave_the_policy_alone():
    torch.manual_seed(1)
    model = build_model(ModelConfig.small())
    recs = _turn_records(model, n=4)
    for r in recs:
        r["q"] = np.array([0.5, 0.5], np.float32)
    args = SimpleNamespace(minibatch=64, branch_temp=0.1, branch_clip=3.0, branch_coef=1.0, branch_epochs=1, max_grad_norm=1.0)
    stats = branch_update(model, torch.optim.SGD(model.parameters(), lr=0.0), branch_targets(model, recs, args, "cpu"), args, "cpu")
    assert abs(stats["branch_turn/kl"]) < 1e-4  # the target is the policy itself


def test_search_points_compare_the_policys_top_pairs(teams):
    torch.manual_seed(0)
    model = build_model(ModelConfig.small())
    learner = sim.make_agent("neural", InferenceBatcher(model), record=True, name="learner")
    support = branch.Support()
    br = branch.Brancher([learner], frac=0.0, support=support, seed=0, search_frac=1.0, search_p=1.0, search_max=2)
    games = [sim.Game(learner, learner, "self") for _ in range(6)]
    results, _ = sim.play(games, teams, concurrency=6, seed=3, hook=br)
    assert all(r.error is None for r in results)
    learner.player.take_episodes()
    points = br.take()
    assert points and all(p.search and p.kind == "turn" for p in points)  # no support or preview points
    assert len(points) <= 2 * len(games)
    recs, stats = branch.branch_round(points, k=3, playouts=5, horizon=2, preview_horizon=3, concurrency=64,
                                      support=support, seed=1, search_k=3, search_playouts=2, search_horizon=1)
    assert stats.errors == 0 and recs
    for p in points:
        assert 2 <= len(p.options) <= 3 and [o.label for o in p.options] == [f"top{j + 1}" for j in range(len(p.options))]
        assert all(branch.legal_turn(p.obs, o.a1, o.a2) for o in p.options)
        assert all(len(v) == 2 for v in p.values)  # search_playouts, not playouts
    assert all(r["search"] for r in recs)


def test_branched_play_hooks_only_a_share_of_the_games(teams):
    from vgcbot.workers import branched_play

    torch.manual_seed(0)
    model = build_model(ModelConfig.small())
    learner = sim.make_agent("neural", InferenceBatcher(model), record=True, name="learner")
    heur = sim.make_agent("heuristic")
    games = [sim.Game(learner, learner, "self") for _ in range(10)] + [sim.Game(learner, heur, "heuristic") for _ in range(6)]
    settings = {"frac": 0.0, "p_turn": 0.3, "max_turns": 2, "preview": True, "options": 3, "playouts": 2,
                "horizon": 2, "preview_horizon": 3, "search_frac": 0.25, "search_p": 1.0, "search_max": 1,
                "search_options": 3, "search_playouts": 2, "search_horizon": 1}
    results, stats, recs, bstats = branched_play(games, teams, concurrency=16, seed=4, learner=learner, branch=settings)
    assert len(results) == len(games) and all(r.error is None for r in results)
    assert stats.games == len(games)
    assert sorted(r.label for r in results) == sorted(g.label for g in games)
    assert 0 < len(recs) < len(games) and all(r["search"] for r in recs)
    assert bstats.errors == 0
