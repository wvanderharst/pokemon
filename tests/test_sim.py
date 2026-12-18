"""Battles in-process on pikapro (skipped when pikapro is not installed)."""

import json

import numpy as np
import pytest
import torch

pikapro = pytest.importorskip("pikapro")

from vgcbot import sim  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.encoder import FIELD_F, MON_F, MOVE_F  # noqa: E402
from vgcbot.model import ModelConfig, build_model, save_checkpoint  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402


@pytest.fixture(scope="module")
def teams():
    return sim.usable_teams(load_pool()[:40])


def test_format_is_reg_md():
    assert sim.SHOWDOWN_FORMAT == "gen9championsvgc2026regmd"
    assert pikapro.Battle(sim.FORMAT, [load_pool()[0]] * 2, seed=0).format


def test_heuristic_beats_random(teams):
    h, r = sim.make_agent("heuristic"), sim.make_agent("random")
    results, stats = sim.play([sim.Game(h, r, "random") for _ in range(40)], teams, seed=1)
    assert len(results) == 40 and stats.errors == 0 and stats.fallbacks == 0
    assert sim.win_rate(results)["random"][0] > 0.75
    assert {r.a_side for r in results} == {0, 1}  # both seats


def test_neural_player_records_episodes(teams):
    torch.manual_seed(0)
    learner = sim.make_agent("neural", InferenceBatcher(build_model(ModelConfig.small())), record=True)
    heur = sim.make_agent("heuristic")
    games = [sim.Game(learner, learner, "self") for _ in range(6)] + [sim.Game(learner, heur, "heuristic") for _ in range(6)]
    results, stats = sim.play(games, teams, concurrency=8, seed=2)
    assert stats.errors == 0 and stats.rejected == 0 and stats.fallbacks == 0
    assert learner.player.fallback_orders == 0
    assert stats.neural_decisions > 0 and stats.forward_passes < stats.neural_decisions  # batched
    episodes = learner.player.take_episodes()
    assert len(episodes) == 6 * 2 + 6  # both seats of self-play learn
    for ep in episodes:
        assert ep["reward"] in (0.0, 0.5, 1.0)
        kinds = [s["kind"] for s in ep["steps"]]
        assert kinds[0] == "preview" and "turn" in kinds
        for s in ep["steps"]:
            if s["kind"] == "turn":
                assert s["obs"]["mon_x"].shape == (12, MON_F)
                assert s["obs"]["move_x"].shape == (12, 4, MOVE_F)
                assert s["obs"]["field_x"].shape == (FIELD_F,)
                assert s["obs"]["mask"][0, s["a1"]] and s["opp"].shape == (2,)
    labelled = np.mean([o >= 0 for e in episodes for s in e["steps"] if s["kind"] == "turn" for o in s["opp"]])
    assert labelled > 0.3


def test_teacher_samples(teams):
    t = sim.make_agent("teacher", record=True)
    sim.play([sim.Game(t, t, "teacher") for _ in range(10)], teams, seed=3)
    assert len(t.player.samples) > 40
    assert all(s["z"] in (0.0, 0.5, 1.0) for s in t.player.samples)
    assert all(s["obs"]["mask"][0, s["a1"]] for s in t.player.samples)


def test_same_seed_same_games(teams):
    h = sim.make_agent("heuristic")
    a, _ = sim.play([sim.Game(h, h, "x") for _ in range(10)], teams, seed=4)
    b, _ = sim.play([sim.Game(h, h, "x") for _ in range(10)], teams, seed=4)
    # the engine and the team draw are seeded; poke-env's heuristic itself draws from `random`
    assert [r.a_side for r in a] == [r.a_side for r in b]


def test_ppo_iteration_and_evaluation(tmp_path):
    from vgcbot import evaluate, train_ppo

    torch.manual_seed(0)
    ckpt = tmp_path / "init.pt"
    save_checkpoint(ckpt, build_model(ModelConfig.small()), stage="test")
    out = tmp_path / "ppo"
    train_ppo.main(["--init", str(ckpt), "--iters", "1", "--battles-per-iter", "16", "--minibatch", "64", "--out", str(out)])
    row = json.loads((out / "log.jsonl").read_text().splitlines()[-1])
    assert row["iter"] == 1 and row["sim_errors"] == 0 and row["decisions"] > 0
    res = evaluate.run_eval_sim(str(out / "latest.pt"), "random", 10, teams=load_pool()[:20])
    assert res["games"] == 10 and res["errors"] == 0 and res["illegal_fallbacks"] == 0


def test_rollout_workers_match_the_in_process_format():
    from vgcbot.workers import RolloutWorkers

    torch.manual_seed(0)
    model = build_model(ModelConfig.small())
    past = build_model(ModelConfig.small())
    workers = RolloutWorkers(2, model, load_pool()[:20], mix={"self": 0.5, "past": 0.25, "heuristic": 0.25}, concurrency=8)
    try:
        league = [("past", InferenceBatcher(past))]
        for it in range(2):  # the second call sends no league weights again
            episodes, results, stats, wall, (recs, bstats) = workers.run(model.state_dict(), league, 10, [it * 10, it * 10 + 1])
            assert recs == [] and bstats == []
            assert len(results) == 10 and all(r.error is None for r in results)
            assert sum(st.games for st in stats) == 10
            assert {r.label for r in results} <= {"self", "past", "heuristic"}
            assert len(episodes) >= 10
            step = next(s for e in episodes for s in e["steps"] if s["kind"] == "turn")
            assert step["obs"]["mon_x"].dtype == np.float16 and step["obs"]["species"].dtype == np.int64
            assert workers.sent == [{"past"}, {"past"}]
    finally:
        workers.close()
    assert not any(p.is_alive() for p in workers.procs)


def test_remote_inference_plays_the_same_way():
    """Workers whose network games are played by the calling process (the inference
    server): the same episodes and results as local workers give, and a network the
    server does not know fails the job instead of hanging it."""
    from vgcbot.workers import RolloutWorkers

    torch.manual_seed(0)
    model = build_model(ModelConfig.small())
    past = build_model(ModelConfig.small())
    workers = RolloutWorkers(2, model, load_pool()[:20], mix={"self": 0.5, "past": 0.25, "heuristic": 0.25},
                             concurrency=8, remote=True)
    try:
        league = [("past", InferenceBatcher(past))]
        serve = {"learner": InferenceBatcher(model), "past": league[0][1]}
        episodes, results, stats, wall, _ = workers.run(model.state_dict(), league, 10, [0, 1], serve=serve)
        assert len(results) == 10 and all(r.error is None for r in results)
        assert len(episodes) >= 10 and workers.served["rows"] > 0
        assert workers.served["requests"] >= workers.served["passes"] > 0
        step = next(s for e in episodes for s in e["steps"] if s["kind"] == "turn")
        assert step["obs"]["mon_x"].dtype == np.float16 and step["value"] is not None
        with pytest.raises(RuntimeError, match="no network"):
            workers.run(model.state_dict(), league, 4, [2, 3], serve={"past": league[0][1]})
    finally:
        workers.close()
    assert not any(p.is_alive() for p in workers.procs)


def _weights(path):
    return torch.load(path, weights_only=False)["state_dict"]


def test_ppo_resume_continues_exactly(tmp_path):
    from vgcbot import train_ppo

    torch.manual_seed(0)
    ckpt = tmp_path / "init.pt"
    save_checkpoint(ckpt, build_model(ModelConfig.small()), stage="test")
    common = ["--init", str(ckpt), "--battles-per-iter", "8", "--concurrency", "8", "--minibatch", "64",
              "--snapshot-every", "1", "--league-size", "2", "--za-adapt"]
    train_ppo.main(common + ["--iters", "3", "--out", str(tmp_path / "a")])
    b = tmp_path / "b"
    train_ppo.main(common + ["--iters", "2", "--out", str(b)])  # "interrupted" after iteration 2
    train_ppo.main(common + ["--iters", "3", "--out", str(b), "--resume"])
    rows = [json.loads(r) for r in (b / "log.jsonl").read_text().splitlines()]
    assert [r["iter"] for r in rows] == [1, 2, 3]
    st = torch.load(b / "resume.pt", weights_only=False)
    assert st["iter"] == 3 and [n for n, _ in st["league"]] == ["iter_2", "iter_3"]
    wa, wb = _weights(tmp_path / "a" / "latest.pt"), _weights(b / "latest.pt")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    rows_a = [json.loads(r) for r in (tmp_path / "a" / "log.jsonl").read_text().splitlines()]
    assert [r["za_coef"] for r in rows_a] == [r["za_coef"] for r in rows]  # the adaptive weight resumes too
    assert st["za"] == torch.load(tmp_path / "a" / "resume.pt", weights_only=False)["za"]
    train_ppo.main(common + ["--iters", "3", "--out", str(b), "--resume"])  # nothing left to do


def test_bc_resume_reuses_games_and_epochs(tmp_path, monkeypatch, capsys):
    from vgcbot import train_bc

    common = ["--games", "12", "--concurrency", "12", "--model", "small", "--epochs", "2", "--batch", "32"]
    a = tmp_path / "a"
    train_bc.main(common + ["--out", str(a)])
    calls = {"n": 0}
    real = train_bc.accuracy

    def stop_in_epoch_2(*args, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt  # killed during epoch 2's validation, after epoch 1 was saved
        return real(*args, **kw)

    b = tmp_path / "b"
    monkeypatch.setattr(train_bc, "accuracy", stop_in_epoch_2)
    with pytest.raises(KeyboardInterrupt):
        train_bc.main(common + ["--out", str(b), "--data", str(a / "bc_data.npz")])
    assert (b / "bc_resume.pt").exists() and not (b / "bc.pt").exists()
    monkeypatch.setattr(train_bc, "accuracy", real)
    (b / "bc_data.npz").write_bytes((a / "bc_data.npz").read_bytes())  # as if b had collected them
    capsys.readouterr()
    train_bc.main(common + ["--out", str(b), "--resume"])
    log = capsys.readouterr().out
    assert "reusing the games" in log and "resuming after epoch 1/2" in log
    assert not (b / "bc_resume.pt").exists()
    wa, wb = _weights(a / "bc.pt"), _weights(b / "bc.pt")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
