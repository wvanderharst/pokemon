"""The learned belief: labels match the engine, draws stay legal, search reads it."""

import numpy as np
import pytest
import torch

from vgcbot import belief as B
from vgcbot import belief_model as BM
from vgcbot import sim
from vgcbot.teams import load_pool


@pytest.fixture(scope="module")
def teams():
    return sim.usable_teams(load_pool("data/teams_tournament.packed")[:200])


def _grab(teams, n=8, seed=4):
    h = sim.make_agent("heuristic")
    rows, matches = [], []

    class Grab:
        def __call__(self, i, m):
            for s in (0, 1):
                o = BM.side_obs(m, s)
                lab = BM.labels(m, s, o)
                if lab is not None:
                    rows.append((o, lab))
                    matches.append((m, s))

        def after(self):
            pass

    sim.play([sim.Game(h, h, "h") for _ in range(n)], teams, concurrency=n, seed=seed, fast=True, hook=Grab())
    return rows, matches


def test_labels_match_the_engine(teams):
    rows, _ = _grab(teams)
    assert len(rows) > 50
    for o, lab in rows:
        assert lab["back"].sum() == 4  # four of six brought
        assert (lab["back"][lab["known"]] == 1).all()  # what was seen was brought
        poss = BM.unpack_poss(lab["poss"][None])[0]
        for k in range(6):
            if lab["opt"][k, 0] >= 0:
                assert all(poss[k, c, lab["opt"][k, c]] for c in range(6))


def test_spread_draws_are_legal():
    rng = np.random.default_rng(0)
    net = BM.BeliefNet(BM.ModelConfig.small())
    s = BM.BeliefSampler(net, uniform=0.1)
    a = B.all_possible().copy()
    a[5, : 3 * 20] = False  # speed at least 20 points
    probs = rng.random((6, B.N_OPT))
    for _ in range(200):
        pts, nature = s.sample_spread(a, probs, rng)
        assert sum(pts) <= B.MAX_POINTS and max(pts) <= B.MAX_PER_STAT
        o = B.spread_option(pts, nature)
        assert all(a[c, o[c]] for c in range(6)), (pts, nature)


def test_spread_draws_follow_the_odds():
    rng = np.random.default_rng(1)
    s = BM.BeliefSampler(BM.BeliefNet(BM.ModelConfig.small()), uniform=0.0)
    a = B.all_possible()
    probs = np.full((6, B.N_OPT), 1e-6)
    probs[:, 0::3] = probs[:, 1::3] = probs[:, 2::3] = 1e-6
    probs[0, 3 * 32 + 1] = 1.0  # all in HP
    probs[5, 3 * 32 + 2] = 1.0  # all in speed, raised by the nature
    probs[1:5, 1] = 1.0
    probs[1:5, 0] = 1.0
    hits = 0
    for _ in range(100):
        pts, nature = s.sample_spread(a, probs, rng)
        hits += pts[0] == 32 and pts[5] == 32 and B.spread_option(pts, nature)[5] == 3 * 32 + 2
    assert hits > 80


def test_back_draws_follow_the_odds():
    rng = np.random.default_rng(2)
    s = BM.BeliefSampler(BM.BeliefNet(BM.ModelConfig.small()), uniform=0.0)
    pool = ["a", "b", "c", "d"]
    got = [tuple(sorted(s.pick_back(pool, 2, {"a": 0.95, "b": 0.9, "c": 0.05, "d": 0.05}, rng))) for _ in range(300)]
    assert got.count(("a", "b")) > 200
    assert all(len(set(x)) == 2 for x in got)


def test_training_learns_and_search_reads_it(teams, tmp_path):
    rows, matches = _grab(teams, n=6, seed=7)
    obs = {k: np.stack([o[k] for o, _ in rows]) for k in rows[0][0]}
    lab = {k: np.stack([l[k] for _, l in rows]) for k in rows[0][1]}
    torch.manual_seed(0)
    net = BM.BeliefNet(BM.ModelConfig.small())
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    idx = np.arange(len(rows))
    first = None
    for _ in range(30):
        o, l = BM._batch(obs, lab, idx)
        d = BM.losses(net, o, l, "cpu")
        first = float(d["stat_nll"]) if first is None else first
        opt.zero_grad()
        d["loss"].backward()
        opt.step()
    assert float(d["stat_nll"]) < first - 0.3
    path = tmp_path / "b.pt"
    BM.save_belief(path, net)
    sampler = BM.BeliefSampler(BM.load_belief(path))
    BM.set_belief_model(sampler)
    try:
        m, s = matches[-1]
        if not hasattr(m.b, "respec"):
            pytest.skip("engine without respec")
        c = m.fork(seed=3, respec_for=s)
        assert sampler.calls >= 1
        assert len(c.b.state().sides[1 - s].team) == 4
    finally:
        BM.set_belief_model(None)
