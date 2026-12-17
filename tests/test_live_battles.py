"""Plays real battles on a local Showdown server (skipped when none is running).

Start one with:  node pokemon-showdown start 8000 --no-security
"""

import asyncio
import socket

import numpy as np
import pytest
import torch

from vgcbot.arena import Seat, make_player, play_pairs
from vgcbot.batcher import InferenceBatcher
from vgcbot.encoder import FIELD_F, MON_F, MOVE_F
from vgcbot.model import ModelConfig, build_model
from vgcbot.teams import load_pool

PORT = 8000


def server_up() -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("localhost", PORT)) == 0


pytestmark = pytest.mark.skipif(not server_up(), reason="no local Showdown server on port 8000")


def test_neural_player_plays_legal_vgc_battles():
    torch.manual_seed(0)
    batcher = InferenceBatcher(build_model(ModelConfig.small()))
    teams = load_pool()
    me = make_player(Seat("neural", batcher, record=True), port=PORT, teams=teams, battle_format="gen9championsvgc2026regmd", concurrent=8, seed=1)
    them = make_player(Seat("random"), port=PORT, teams=teams, battle_format="gen9championsvgc2026regmd", concurrent=8, seed=2)
    asyncio.run(play_pairs([(me, them, 8)]))
    assert me.n_finished_battles == 8
    assert me.fallback_orders == 0
    episodes = me.take_episodes()
    assert len(episodes) == 8
    for ep in episodes:
        kinds = [s["kind"] for s in ep["steps"]]
        assert kinds[0] == "preview" and kinds.count("preview") == 1
        assert ep["reward"] in (-1.0, 0.0, 1.0)
        for s in ep["steps"]:
            o = s["obs"]
            assert o["mon_x"].shape == (12, MON_F)
            assert o["move_x"].shape == (12, 4, MOVE_F)
            assert o["field_x"].shape == (FIELD_F,)
            assert np.isfinite(o["mon_x"]).all() and np.isfinite(o["move_x"]).all()
            if s["kind"] == "turn":
                assert o["mask"][0, s["a1"]]
