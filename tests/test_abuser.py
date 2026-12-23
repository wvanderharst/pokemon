"""vgcbot.abuser: the training opponent that answers the learner's habits."""
import numpy as np
import pytest
import torch

pytest.importorskip("pikapro")

from vgcbot import abuser, counted, sim  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.model import ModelConfig, build_model  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402

pytestmark = pytest.mark.skipif(not counted.available(), reason="pikapro without the search in Rust")
TINY = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)


@pytest.fixture(scope="module")
def teams():
    return sim.usable_teams(load_pool("data/teams_tournament.packed")[:60])


def _agents():
    torch.manual_seed(0)
    b = InferenceBatcher(build_model(TINY).eval())
    return sim.make_agent("neural", b, record=True, name="learner"), sim.make_agent("neural", b, name="abuse")


def test_it_plays_the_best_answer_to_the_habit(teams, monkeypatch):
    learner, bad = _agents()
    hook = abuser.Abuser(bad, learner, options=2, replies=6, min_prob=0.0, seed=1)
    seen = []
    plain = abuser.rust_search

    def search(batcher, add, threads):
        s = plain(batcher, add, threads)
        seen.append(s.copies)
        return s

    monkeypatch.setattr(abuser, "rust_search", search)
    res, st = sim.play([sim.Game(learner, bad, "abuse")] * 6, teams, concurrency=6, seed=2, hook=hook)
    assert st.errors == 0 and st.rejected == 0 and all(r.error is None for r in res)
    assert hook.turns > 6 and hook.boards == sum(seen) > 4 * hook.turns
    eps = learner.player.take_episodes()
    assert len(eps) == 6 and all(e["steps"] for e in eps)  # the learner learns from every one of them


def test_it_leaves_other_games_alone(teams):
    learner, bad = _agents()
    hook = abuser.Abuser(bad, learner, seed=1)
    sim.play([sim.Game(learner, learner)] * 2, teams, concurrency=2, seed=3, hook=hook)
    assert hook.turns == 0


@pytest.mark.parametrize("remote", [False, True])
def test_workers_play_it(teams, remote):
    from vgcbot.workers import RolloutWorkers

    model = build_model(TINY).eval()
    w = RolloutWorkers(1, model, teams, mix={"self": 0.5, "abuse": 0.5}, concurrency=8, threads=1, remote=remote)
    try:
        eps, res, stats, _, _ = w.run(model.state_dict(), [], 12, [5],
                                      serve={"learner": InferenceBatcher(model)} if remote else None)
    finally:
        w.close()
    assert {r.label for r in res} == {"self", "abuse"} and all(r.error is None for r in res)
    n = sum(r.label == "abuse" for r in res)
    assert len(eps) == 2 * (12 - n) + n
