"""poke-env players.

NeuralPlayer plays with the transformer through an InferenceBatcher. With
record=True it keeps every decision (observation, action, log-prob, value)
and, when a battle ends, the result, which is what PPO trains on.

RecordingHeuristicPlayer is poke-env's SimpleHeuristicsPlayer that also
writes down (observation, slot actions) pairs: the teacher for behaviour
cloning, the warm start that ps-ppo, pokemon-showdown-rl and mikumiku used
before self-play.
"""

from __future__ import annotations

import numpy as np
from poke_env.battle import AbstractBattle, DoubleBattle
from poke_env.environment.doubles_env import DoublesEnv
from poke_env.player import Player, SimpleHeuristicsPlayer
from poke_env.player.battle_order import BattleOrder

from .batcher import InferenceBatcher
from .encoder import encode_battle, potential


class NeuralPlayer(Player):
    def __init__(self, batcher: InferenceBatcher, *, record: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.batcher = batcher
        self.record = record
        self._steps: dict[str, list[dict]] = {}
        self.episodes: list[dict] = []
        self.fallback_orders = 0

    # Team preview -----------------------------------------------------------
    def teampreview(self, battle: AbstractBattle):
        return self._teampreview(battle)

    async def _teampreview(self, battle: AbstractBattle) -> str:
        obs = encode_battle(battle)
        picks, logp, value = await self.batcher.preview(obs)
        team = list(battle.team.values())
        for i in picks:
            team[i]._selected_in_teampreview = True
        if self.record:
            self._steps.setdefault(battle.battle_tag, []).append(
                {"kind": "preview", "obs": obs, "picks": picks, "logp": logp, "value": value, "phi": potential(battle)}
            )
        return "/team " + "".join(str(i + 1) for i in picks)

    # Turns ------------------------------------------------------------------
    def choose_move(self, battle: AbstractBattle):
        return self._choose(battle)

    async def _choose(self, battle: AbstractBattle) -> BattleOrder:
        assert isinstance(battle, DoubleBattle), "this bot plays doubles"
        obs = encode_battle(battle)
        a1, a2, logp, value = await self.batcher.act(obs)
        try:
            order = DoublesEnv.action_to_order(np.array([a1, a2]), battle, strict=True)
            ok = True
        except ValueError:
            self.fallback_orders += 1
            order = self.choose_random_doubles_move(battle)
            ok = False
        if self.record and ok:
            self._steps.setdefault(battle.battle_tag, []).append(
                {"kind": "turn", "obs": obs, "a1": a1, "a2": a2, "logp": logp, "value": value, "phi": potential(battle)}
            )
        return order

    # End of battle ------------------------------------------------------------
    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        steps = self._steps.pop(battle.battle_tag, [])
        if self.record and steps:
            reward = 1.0 if battle.won else (-1.0 if battle.lost else 0.0)
            self.episodes.append(
                {"steps": steps, "reward": reward, "final_phi": potential(battle), "opponent": battle.opponent_username}
            )

    def take_episodes(self) -> list[dict]:
        out, self.episodes = self.episodes, []
        return out


class RecordingHeuristicPlayer(SimpleHeuristicsPlayer):
    """The heuristic teacher; keeps (obs, a1, a2, battle tag) for every decision."""

    def __init__(self, *args, record: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.record = record
        self.samples: list[tuple[dict, int, int, str]] = []

    def choose_move(self, battle: AbstractBattle):
        order = super().choose_move(battle)
        if self.record and isinstance(battle, DoubleBattle):
            try:
                a = DoublesEnv.order_to_action(order, battle, strict=True)
            except (ValueError, AssertionError):
                return order
            if a[0] >= 0 and a[1] >= 0:
                self.samples.append((encode_battle(battle), int(a[0]), int(a[1]), battle.battle_tag))
        return order
