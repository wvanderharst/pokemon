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


def test_old_opponents_come_from_the_whole_run(tmp_path):
    from types import SimpleNamespace

    from vgcbot.train_ppo import Old

    for i in range(3, 33, 3):
        (tmp_path / f"iter_{i:05d}.pt").touch()
    league = SimpleNamespace(members=[(f"iter_{i}", None) for i in (27, 30)])
    old, seen = Old(3, tmp_path, lambda p: p.name), set()
    for _ in range(200):
        old.draw(league)
        names = [n for n, _ in old.members]
        assert len(names) <= 3 and len(set(names)) == len(names) and not {"iter_27", "iter_30"} & set(names)
        assert all(b == f"iter_{int(n[5:]):05d}.pt" for n, b in old.members)
        seen |= set(names)
    assert seen == {f"iter_{i}" for i in range(3, 27, 3)}
    none = Old(0, tmp_path, None)
    none.draw(league)
    assert none.members == []
