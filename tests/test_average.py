"""--average, --accumulate and --abuse-value of train_ppo."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vgcbot import sim, train_ppo
from vgcbot.batcher import InferenceBatcher
from vgcbot.model import ModelConfig, build_model, load_checkpoint, save_checkpoint
from vgcbot.teams import load_pool

POOL = "data/teams_tournament.packed"
ARGS = dict(epochs=1, minibatch=32, clip=0.2, vf_coef=0.5, ent_coef=0.01, za_coef=0.0, za_preview_coef=0.0, opp_coef=0.25,
            hold_coef=1.0, max_grad_norm=1.0)


@pytest.fixture(scope="module")
def played():
    """A small network and the episodes of a few games against itself, half of them called the abuser's."""
    torch.manual_seed(0)
    model = build_model(ModelConfig.small())
    me = sim.make_agent("neural", InferenceBatcher(model), record=True, name="learner")
    sim.play([sim.Game(me, me, "abuse" if i % 2 else "self") for i in range(6)], sim.usable_teams(load_pool(POOL)[:50]),
             concurrency=6, seed=3)
    model.train(False)
    return model, me.player.take_episodes()


def test_average_into():
    a, b = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
    want = 0.9 * a.weight.detach() + 0.1 * b.weight.detach()
    train_ppo.average_into(a, b, 0.9)
    assert torch.allclose(a.weight, want)


def test_games_against_the_abuser_teach_only_their_own_head(played):
    model, episodes = copy.deepcopy(played[0]), copy.deepcopy(played[1])
    assert {e["against"] for e in episodes} == {"self", "abuse"}
    head = copy.deepcopy(model.value_head)
    before = [s["value"] for e in episodes for s in e["steps"]]
    n = train_ppo.abuse_values(model, head, episodes, torch.device("cpu"))
    assert n == sum(len(e["steps"]) for e in episodes if e["against"] == "abuse")
    assert np.allclose(before, [s["value"] for e in episodes for s in e["steps"]], atol=1e-4)  # the same head still
    with torch.no_grad():
        head[-1].bias.add_(3.0)
    train_ppo.abuse_values(model, head, episodes, torch.device("cpu"))
    now, i = [s["value"] for e in episodes for s in e["steps"]], 0
    for e in episodes:
        for _ in e["steps"]:
            assert (now[i] > before[i] + 0.01) if e["against"] == "abuse" else now[i] == before[i]
            i += 1

    only = [e for e in episodes if e["against"] == "abuse"]
    batches = train_ppo.build_batches(only, 1.0, 0.95, 0.0)
    assert batches[0]["abuse"].all()
    opt = torch.optim.SGD([*model.parameters(), *head.parameters()], lr=0.1)
    own, theirs = copy.deepcopy(model.value_head.state_dict()), copy.deepcopy(head.state_dict())
    stats = train_ppo.ppo_update(model, opt, [("turn", batches[0]), ("preview", batches[1])], SimpleNamespace(**ARGS),
                                 torch.device("cpu"), abuse_head=head)
    assert all(torch.equal(v, own[k]) for k, v in model.value_head.state_dict().items())
    assert any(not torch.equal(v, theirs[k]) for k, v in head.state_dict().items())
    assert "turn/vloss_abuse" in stats and "turn/vloss_own" not in stats  # nothing of the other kind: no number


def test_accumulated_minibatches_are_one_large_batch(played):
    """The step for four minibatches is the step for all of them at once (win chances alone, no clipping)."""
    turns, _ = train_ppo.build_batches(played[1], 1.0, 0.95, 0.0)
    n = len(turns["logp"])
    turns["opp"][:] = -1
    got = []
    for size, every in ((n, 1), (-(-n // 4), 4)):
        model = copy.deepcopy(played[0])
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        args = SimpleNamespace(**{**ARGS, "minibatch": size, "accumulate": every, "clip": 0.0, "ent_coef": 0.0, "max_grad_norm": 1e9})
        flat = {**turns, "adv": np.zeros(n, np.float32)}
        train_ppo.ppo_update(model, opt, [("turn", flat)], args, torch.device("cpu"))
        got.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
    start = torch.cat([p.detach().flatten() for p in played[0].parameters()])
    moved = (got[0] - start).abs().max()
    assert moved > 1e-4 and (got[0] - got[1]).abs().max() < 0.02 * moved


def test_a_run_with_all_three_resumes(tmp_path):
    torch.manual_seed(0)
    init, out = tmp_path / "init.pt", tmp_path / "run"
    save_checkpoint(init, build_model(ModelConfig.small()), stage="test")
    flags = ["--init", str(init), "--teams", POOL, "--out", str(out), "--resume", "--battles-per-iter", "16", "--concurrency", "8",
             "--minibatch", "32", "--accumulate", "2", "--average", "0.5", "--abuse-value", "--abuse-frac", "0.5",
             "--snapshot-every", "1", "--device", "cpu", "--workers", "2", "--remote-inference", "--mix", "self:0.6,past:0.4"]
    train_ppo.main([*flags, "--iters", "1"])
    st = torch.load(out / "resume.pt", weights_only=False)
    assert st["abuse_head"] and len(st["opt"]["param_groups"]) == 2
    train_ppo.main([*flags, "--iters", "2"])
    rows = [json.loads(r) for r in (out / "log.jsonl").read_text().splitlines()]
    assert [r["iter"] for r in rows] == [1, 2] and "turn/vloss_abuse" in rows[1] and "turn/vloss_own" in rows[1]
    w = lambda p: load_checkpoint(p)[0].state_dict()
    a1, a2, m2 = w(out / "average_00001.pt"), w(out / "average.pt"), w(out / "latest.pt")
    assert all(torch.allclose(a2[k], (a1[k] + m2[k]) / 2, atol=1e-5) for k in a1)
    a0, m1 = w(init), w(out / "iter_00001.pt")
    assert all(torch.allclose(a1[k], (a0[k] + m1[k]) / 2, atol=1e-5) for k in a1)
