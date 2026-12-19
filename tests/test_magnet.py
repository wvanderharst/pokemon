"""The magnet pull: zero against itself, positive once the policy moves, annealed."""

import copy
from types import SimpleNamespace

import numpy as np
import torch

from vgcbot import sim
from vgcbot.encoder import collate, encode_battle
from vgcbot.model import ModelConfig, build_model
from vgcbot.policy import evaluate, to_torch
from vgcbot.teams import load_pool
from vgcbot.train_ppo import magnet_coef, magnet_kl


def _obs(n=4):
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:50])
    h = sim.make_agent("heuristic")
    got = []

    class Grab:
        def __call__(self, i, m):
            if len(got) < n and m.b.state().turn >= 1:
                got.append(encode_battle(m.feeders[0].battle))

        def after(self):
            pass

    sim.play([sim.Game(h, h, "h") for _ in range(4)], teams, concurrency=4, seed=1, hook=Grab())
    return to_torch(collate(got), "cpu")


def test_magnet_kl():
    torch.manual_seed(0)
    model = build_model(ModelConfig.small()).eval()
    magnet = copy.deepcopy(model)
    obs = _obs()
    a = torch.zeros(len(obs["species"]), dtype=torch.long)
    out = evaluate(model, obs, a, a)
    assert magnet_kl(out.joint, magnet, obs).abs().max() < 1e-4
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    out = evaluate(model, obs, a, a)
    kl = magnet_kl(out.joint, magnet, obs)
    assert (kl > 0).all() and torch.isfinite(kl).all()
    kl.mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert all(p.grad is None for p in magnet.parameters())


def test_magnet_coef_anneals():
    args = SimpleNamespace(magnet_coef=0.05, magnet_power=0.3)
    c = [magnet_coef(args, it, 100) for it in (100, 101, 110, 200)]
    assert c[0] == 0.05 and np.all(np.diff(c) < 0)
    assert magnet_coef(SimpleNamespace(magnet_coef=0.0, magnet_power=0.3), 5, 1) == 0.0
