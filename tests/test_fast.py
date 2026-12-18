"""The engine-side observation (vgcbot.fast) against the Python encoder.

Skipped unless pikapro was built with the vgcbot observation (scripts/build_pikapro.sh).
"""

import numpy as np
import pytest
import torch

pikapro = pytest.importorskip("pikapro")

from vgcbot import encoder as enc  # noqa: E402
from vgcbot import fast, sim  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.model import ModelConfig, build_model  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402

pytestmark = pytest.mark.skipif(not fast.available(), reason="pikapro without the vgcbot observation")


@pytest.fixture(scope="module")
def teams():
    return sim.usable_teams(load_pool()[:40])


class Compare:
    """At every decision of a heuristic game, the Python and engine observations side by side."""

    def __init__(self):
        self.states = 0
        self.diff = {}
        self.choices = 0
        self.choice_diff = []
        self.slow_refused = 0
        self.rng = np.random.default_rng(0)

    def __call__(self, i, m):
        from pikapro.compat.poke_env import choice_text
        from poke_env.environment import DoublesEnv

        for s in (0, 1):
            if m.b.request_kind(s) == "wait":
                continue
            battle = m.feeders[s].battle
            py, rs = enc.encode_battle(battle), sim.fast_obs(m, s)
            self.states += 1
            assert py.keys() <= rs.keys() and {"est_x", "dmg_x"} <= py.keys()
            for k in py:
                if not np.allclose(py[k], rs[k], atol=1e-4):
                    self.diff[k] = self.diff.get(k, 0) + 1
            if m.b.request_kind(s) != "move" or not np.array_equal(py["mask"], rs["mask"]):
                continue
            a1, a2 = (int(self.rng.choice(np.nonzero(py["mask"][p])[0])) for p in (0, 1))
            try:
                order = DoublesEnv.action_to_order(np.array([a1, a2]), battle, strict=True)
            except ValueError:
                continue
            self.choices += 1
            quick = str(m.b.parse_choice(s, fast.choice(rs, a1, a2)))  # the engine accepts it
            try:
                slow = str(m.b.parse_choice(s, choice_text(order.message)))
            except ValueError:  # poke-env's order is refused (Milk Drink needs a target in Champions)
                self.slow_refused += 1
                continue
            if slow != quick:
                self.choice_diff.append((order.message, fast.choice(rs, a1, a2)))


def _parity(games, teams, seed):
    cmp = Compare()
    _, stats = sim.play(games, teams, concurrency=8, seed=seed, hook=cmp)
    assert stats.errors == 0 and cmp.states > 100
    # The two agree but where poke-env loses track: Illusion (it merges Zoroark
    # with the Pokémon it poses as). Allow a trace of that, nothing more.
    for k, n in cmp.diff.items():
        assert n <= 0.005 * cmp.states, (k, n, cmp.states)
    return cmp


def test_parity_with_python_encoder(teams):
    h = sim.make_agent("heuristic")
    cmp = _parity([sim.Game(h, h, "h") for _ in range(16)], teams, 5)
    assert cmp.choices > 50 and not cmp.choice_diff, cmp.choice_diff[:5]


def test_parity_with_megas(teams):
    """A network player Mega Evolves (the heuristic never does)."""
    torch.manual_seed(1)
    net = sim.make_agent("neural", InferenceBatcher(build_model(ModelConfig.small())))
    _parity([sim.Game(net, net, "self") for _ in range(12)], teams, 9)


def test_preview_choice():
    assert fast.preview_choice([2, 0, 5, 1]) == "team 3162"


def test_fast_play_records_episodes(teams):
    torch.manual_seed(0)
    learner = sim.make_agent("neural", InferenceBatcher(build_model(ModelConfig.small())), record=True)
    heur = sim.make_agent("heuristic")
    games = [sim.Game(learner, learner, "self") for _ in range(4)] + [sim.Game(learner, heur, "heuristic") for _ in range(4)]
    results, stats = sim.play(games, teams, concurrency=8, seed=3, fast=True)
    assert len(results) == 8 and stats.errors == 0 and stats.rejected == 0
    episodes = learner.player.take_episodes()
    assert len(episodes) == 4 * 2 + 4
    for ep in episodes:
        assert ep["reward"] in (0.0, 0.5, 1.0) and -1.0 <= ep["final_phi"] <= 1.0
        kinds = [s["kind"] for s in ep["steps"]]
        assert kinds[0] == "preview" and "turn" in kinds
        for s in ep["steps"]:
            assert not any(k.startswith("_") for k in s["obs"])
            if s["kind"] == "turn":
                assert s["obs"]["mon_x"].shape == (12, enc.MON_F)
                assert s["obs"]["mask"][0, s["a1"]] and s["obs"]["mask"][1, s["a2"]]
                assert s["opp"].shape == (2,)
