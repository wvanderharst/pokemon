"""Both slots choose at once: one score per pair of actions, one softmax over the legal pairs."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vgcbot import sim
from vgcbot.actions import N_ACTIONS, joint_mask_np, pair_mask
from vgcbot.encoder import collate, encode_battle
from vgcbot.model import ModelConfig, build_model
from vgcbot.policy import act, evaluate, joint_logits, split_pair, to_torch
from vgcbot.teams import load_pool


@pytest.fixture(scope="module")
def batch():
    obs = []

    def hook(i, m):
        for s in (0, 1):
            if m.b.request_kind(s) in ("move", "switch") and len(obs) < 96:
                obs.append(encode_battle(m.feeders[s].battle))

    h = sim.make_agent("heuristic")
    sim.play([sim.Game(h, h, "x") for _ in range(6)], sim.usable_teams(load_pool()[:20]), concurrency=6, seed=2, hook=hook)
    return to_torch(collate(obs), torch.device("cpu"))


def test_pair_mask_matches_the_rules(batch):
    pm = pair_mask(batch["mask"][:, 0], batch["mask"][:, 1]).numpy()
    m = batch["mask"].numpy()
    for b in range(len(pm)):
        for a1 in range(N_ACTIONS):
            want = joint_mask_np(m[b, 1], a1) if m[b, 0, a1] else np.zeros(N_ACTIONS, bool)
            assert np.array_equal(pm[b, a1], want), (b, a1)
    # forced switches and random masks too
    rng = np.random.default_rng(0)
    for _ in range(200):
        m1, m2 = rng.random((2, N_ACTIONS)) < rng.random(2)[:, None]
        m1[rng.integers(N_ACTIONS)] = True
        got = pair_mask(torch.from_numpy(m1)[None], torch.from_numpy(m2)[None])[0].numpy()
        for a1 in range(N_ACTIONS):
            want = joint_mask_np(m2, a1) if m1[a1] else np.zeros(N_ACTIONS, bool)
            assert np.array_equal(got[a1], want)


def test_act_draws_legal_pairs_from_one_softmax(batch):
    torch.manual_seed(0)
    model = build_model(ModelConfig.small()).eval()
    pm = pair_mask(batch["mask"][:, 0], batch["mask"][:, 1])
    rows = torch.arange(len(pm))
    for greedy in (False, True):
        a1, a2, logp, _ = act(model, batch, greedy=greedy)
        assert pm[rows, a1, a2].all()
        with torch.no_grad():
            out = evaluate(model, batch, a1, a2)
        assert torch.allclose(out.logp, logp, atol=1e-4)
    with torch.no_grad():
        h, mv = model.encode(batch)
        lj, _ = joint_logits(model, h, mv, batch)
    b1, b2 = split_pair(lj.argmax(-1))
    g1, g2, _, _ = act(model, batch, greedy=True)
    assert torch.equal(b1, g1) and torch.equal(b2, g2)  # the best pair over all of them
    assert torch.allclose(F.softmax(lj, -1).sum(-1), torch.ones(len(lj)))


def test_pairs_start_as_the_sum_of_slot_scores(batch):
    torch.manual_seed(0)
    model = build_model(ModelConfig.small()).eval()
    with torch.no_grad():
        h, mv = model.encode(batch)
        pl = model.pair_logits(h, mv, batch)
        u1, u2 = model.slot_logits(h, mv, batch, 0), model.slot_logits(h, mv, batch, 1)
    assert torch.allclose(pl, u1[:, :, None] + u2[:, None, :])
