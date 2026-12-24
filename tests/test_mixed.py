"""vgcbot.mixed: the calculated mix, and the habit-knower that is told it."""
import numpy as np
import pytest
import torch

pytest.importorskip("pikapro")

from vgcbot import abuser, counted, mixed, sim  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.model import ModelConfig, build_model  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402

pytestmark = pytest.mark.skipif(not counted.available(), reason="pikapro without the search in Rust")
TINY = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)


def test_solve_mixes_where_one_option_is_punished():
    x, v = mixed.solve([[1, 0], [0, 1]], [0.9, 0.1], pull=0.0)
    assert np.allclose(x, 0.5, atol=0.02) and abs(v - 0.5) < 0.02
    x, v = mixed.solve([[1, 0], [0.4, 0.4]], [0.5, 0.5], pull=0.0, pure=True)
    assert x.tolist() == [0, 1] and v == 0.4
    x, _ = mixed.solve([[0.6, 0.7], [0.2, 0.3]], [0.5, 0.5])
    assert x.tolist() == [1, 0]  # nothing to mix: one option is always better


def test_it_plays_its_mix_and_the_abuser_hears_it(monkeypatch):
    torch.manual_seed(0)
    b = InferenceBatcher(build_model(TINY).eval())
    bot, bad = sim.make_agent("neural", b, name="bot"), sim.make_agent("neural", b, name="abuse")
    hook = mixed.Mixed(bot, options=3, other=1, replies=6, seed=1)
    ab = abuser.Abuser(bad, bot, options=8, replies=6, seed=1, known=hook.known)
    told = []
    plain = ab.after

    def after():
        told.append({k: v for k, v in hook.known.items()})
        plain()

    monkeypatch.setattr(ab, "after", after)
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:60])
    res, st = sim.play([sim.Game(bot, bad)] * 4, teams, concurrency=4, seed=2, hook=abuser.Hooks(hook, ab))
    assert st.errors == 0 and st.rejected == 0 and all(r.error is None for r in res)
    assert hook.turns > 4 and ab.turns > 4
    assert sum(len(t) for t in told) == hook.turns
    assert all(abs(sum(p for _, p in v) - 1) < 1e-9 for t in told for v in t.values())


def test_solve_near_keeps_the_networks_odds_between_equals_and_holds_up():
    prior = [0.7, 0.2, 0.1]
    x, _ = mixed.solve_near(np.full((3, 4), 0.6), prior)
    assert np.allclose(x, prior, atol=1e-3)
    x, _ = mixed.solve_near([[0.5, 0.5], [0.8, 0.8]], [0.9, 0.1])
    assert x[1] > 0.99
    rng = np.random.default_rng(0)
    for _ in range(20):
        t = rng.uniform(0.2, 0.8, (6, 14))
        best, _ = counted.regret_matching(t, 5000)
        x, v = mixed.solve_near(t, rng.dirichlet(np.ones(6) * 3))
        assert abs(x.sum() - 1) < 1e-9 and v > (best @ t).min() - 0.06


def test_workers_solve_turns_and_the_network_learns_them():
    from types import SimpleNamespace

    from vgcbot.train_ppo import teach_update
    from vgcbot.workers import RolloutWorkers

    torch.manual_seed(0)
    model = build_model(TINY).eval()
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:60])
    w = RolloutWorkers(1, model, teams, mix={"self": 0.5, "abuse": 0.5}, concurrency=8, threads=1, remote=True,
                       teach={"p": 0.5, "options": 4, "replies": 6})
    try:
        eps, res, _, _, (recs, bstats) = w.run(model.state_dict(), [], 12, [5], serve={"learner": InferenceBatcher(model)})
    finally:
        w.close()
    assert all(r.error is None for r in res) and not bstats and len(recs) > 10
    for r in recs:
        assert len(r["a1"]) == len(r["a2"]) == len(r["target"]) and abs(r["target"].sum() - 1) < 1e-5
        assert all(r["obs"]["mask"][0][a] for a in r["a1"])
    args = SimpleNamespace(teach_epochs=30, teach_minibatch=64, teach_coef=1.0, max_grad_norm=1.0)
    st = teach_update(model, torch.optim.Adam(model.parameters(), 3e-3), recs, args, torch.device("cpu"))
    assert st["teach/points"] == len(recs) and st["teach/kl"] < 0.8 * st["teach/kl_first"]
