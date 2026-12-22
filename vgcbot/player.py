"""poke-env players.

NeuralPlayer plays with the transformer through an InferenceBatcher. With
record=True it keeps every decision (observation, action, log-prob, value)
and, when a battle ends, the result (1 win, 0 loss, 0.5 tie) and, for every
turn, what the opponent actually did (read from the battle log), which is
what PPO trains on.

RecordingHeuristicPlayer is poke-env's SimpleHeuristicsPlayer that also
writes down its decisions the same way: the teacher for behaviour cloning,
the warm start that ps-ppo, pokemon-showdown-rl and mikumiku used before
self-play.
"""

from __future__ import annotations

import numpy as np
from poke_env.battle import AbstractBattle, DoubleBattle, Move
from poke_env.environment.doubles_env import DoublesEnv
from poke_env.player import Player, SimpleHeuristicsPlayer
from poke_env.player.battle_order import BattleOrder, DoubleBattleOrder, SingleBattleOrder

from .batcher import InferenceBatcher
from .encoder import encode_battle, opponent_action_labels, opponent_choices, potential


def battle_result(battle: AbstractBattle) -> float:
    return 1.0 if battle.won else (0.0 if battle.lost else 0.5)


def label_opponent_actions(battle: AbstractBattle, steps: list[dict]) -> None:
    """Give every recorded turn decision its opponent-action labels ("opp")."""
    choices = opponent_choices(battle)
    for s in steps:
        if s.get("kind", "turn") != "turn":
            continue
        if s.get("force"):  # a mid-turn replacement: the opponent chose nothing new
            s["opp"] = np.full(2, -1, np.int64)
        else:
            s["opp"] = opponent_action_labels(s["obs"], choices.get(s["turn"]))


class _FirstMove(SingleBattleOrder):
    @property
    def message(self) -> str:
        return "/choose move 1" + (" terastallize" if self.terastallize else "")


class NeuralPlayer(Player):
    def __init__(self, batcher: InferenceBatcher | None, *, record: bool = False, say_win_chance: bool = False,
                 search=None, **kwargs):
        super().__init__(**kwargs)
        self.search = search  # vgcbot.live_search.LiveSearch: search each turn (local server only)
        self.search_errors = 0
        self.search_from_view = False  # search a rebuild from the view, not the local server's input log
        self._comments: dict[str, list[str]] = {}  # battle -> what it considered, to post after the turn
        self._sheets: dict[str, dict[str, str]] = {}
        self.batcher = batcher
        self.record = record
        self.say_win_chance = say_win_chance  # post the network's win probability in the battle chat
        self._steps: dict[str, list[dict]] = {}
        self.episodes: list[dict] = []
        self.fallback_orders = 0

    # Team preview -----------------------------------------------------------
    def teampreview(self, battle: AbstractBattle):
        return self._teampreview(battle)

    async def _teampreview(self, battle: AbstractBattle) -> str:
        obs = encode_battle(battle)
        picks, logp, value = await self.batcher.preview(obs)
        await self._say(battle, value)
        if self.search is not None and self.search.opts.get("preview") is not None:
            picks = await self._searched_team(battle) or picks
        return self.preview_message(battle, obs, picks, logp, value)

    def preview_message(self, battle: AbstractBattle, obs: dict, picks: list[int], logp: float, value: float) -> str:
        """The /team message for the network's picks (and the record of it)."""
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
        await self._comment(battle)
        obs = encode_battle(battle)
        a1, a2, logp, value = await self.batcher.act(obs)
        if not any(battle.force_switch):  # once per turn
            await self._say(battle, value)
            if self.search is not None:
                found = await self._searched(battle)
                if found is not None:
                    a1, a2 = found
                    if self.say_win_chance:
                        self._comments[battle.battle_tag] = list(self.search.comment)
        return self._locked_moves(battle, self.order_for(battle, obs, a1, a2, logp, value))

    # A choice the server refuses is not worth repeating: take its default at once.
    DEFAULT_CHOICE_CHANCE = 1.0

    @staticmethod
    def _locked_moves(battle: DoubleBattle, order: BattleOrder) -> BattleOrder:
        """A Pokémon locked into its move (Outrage, a charging turn) has one move in the
        request, without a target. poke-env sends that move's name, for which Showdown
        now asks a target; `move 1` is what it accepts."""
        if isinstance(order, DoubleBattleOrder):
            for pos, name in enumerate(("first_order", "second_order")):
                slots = (battle.last_request or {}).get("active") or []
                moves = (slots[pos] or {}).get("moves", []) if pos < len(slots) else []
                one = getattr(order, name)
                if len(moves) == 1 and "target" not in moves[0] and isinstance(getattr(one, "order", None), Move):
                    setattr(order, name, _FirstMove(one.order, terastallize=one.terastallize))
        return order

    # The battle as the search rebuilds it without the server's help (vgcbot.view_rebuild):
    # the exact team sent, and the open team sheets the server shows.
    @property
    def next_team(self):
        team = super().next_team
        if team:
            self._sent_teams = (getattr(self, "_sent_teams", []) + [team])[-8:]
        return team

    async def _handle_battle_message(self, split_messages):
        for m in split_messages:
            if len(m) > 3 and m[1] == "showteam":
                self._sheets.setdefault(split_messages[0][0].lstrip(">"), {})[m[2]] = "|".join(m[3:])
        if any(len(m) > 1 and m[1] in ("win", "tie") for m in split_messages):
            battle = self._battles.get(split_messages[0][0].lstrip(">"))
            if battle is not None:  # before the bot leaves the room
                await self._comment(battle)
        return await super()._handle_battle_message(split_messages)

    def view_teams(self, battle: DoubleBattle) -> list[str] | None:
        """[p1, p2] packed teams for vgcbot.view_rebuild: ours as sent, the opponent's sheet."""
        sheets = self._sheets.get(battle.battle_tag, {})
        opp, mine = sheets.get(battle.opponent_role), sheets.get(battle.player_role)
        if not opp or not mine:
            return None
        names = [x.split("|")[0] or x.split("|")[1] for x in mine.split("]")]
        # the team sent for this battle: the last one sent whose Pokémon the sheet shows
        own = next((t for t in reversed(getattr(self, "_sent_teams", []))
                    if [x.split("|")[0] or x.split("|")[1] for x in t.split("]")] == names), None)
        if own is None:
            return None
        return [own, opp] if battle.player_role == "p1" else [opp, own]

    async def _input_log(self, battle: DoubleBattle) -> str | None:
        """The battle's input log from the local server (/vgcbotinputlog)."""
        import asyncio
        import os
        import tempfile

        path = os.path.join(tempfile.gettempdir(), f"vgcbot-{battle.battle_tag}-{battle.turn}.log")
        if os.path.exists(path):
            os.remove(path)
        await self.ps_client.send_message("/vgcbotinputlog " + path.replace("\\", "/"), room=battle.battle_tag)
        for _ in range(100):
            await asyncio.sleep(0.05)
            if os.path.exists(path) and os.path.getsize(path) > 0:
                break
        else:
            return None
        await asyncio.sleep(0.05)  # the write is one call; let it finish
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        os.remove(path)
        return text

    async def _searched_team(self, battle: DoubleBattle) -> list[int] | None:
        """The line-up the search picks at team preview, or None."""
        import asyncio

        try:
            text = await self._input_log(battle)
            if text is None:
                return None
            picks = await asyncio.get_running_loop().run_in_executor(None, self.search.choose_team, text, battle)
        except Exception as e:
            self.search_errors += 1
            self.logger.warning("preview search failed: %s: %s", type(e).__name__, e)
            return None
        if picks is not None and self.say_win_chance:
            self._comments[battle.battle_tag] = list(self.search.comment)
        return picks

    async def _searched(self, battle: DoubleBattle) -> tuple[int, int] | None:
        """The counted search's pair of actions (vgcbot.live_search), or None. Asks the
        local server for the battle's input log first (/vgcbotinputlog)."""
        import asyncio

        if self.search_from_view:
            try:
                teams = self.view_teams(battle)
                if teams is None:
                    return None
                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(None, self.search.choose_view, teams, battle)
            except Exception as e:
                self.search_errors += 1
                self.logger.warning("search failed: %s: %s", type(e).__name__, e)
                return None
        try:
            text = await self._input_log(battle)
            if text is None:
                return None
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self.search.choose, text, battle)
        except Exception as e:  # the network's own choice is always there to fall back on
            self.search_errors += 1
            self.logger.warning("search failed: %s: %s", type(e).__name__, e)
            return None

    async def _comment(self, battle: AbstractBattle) -> None:
        """Post what the search considered in the turn just played (vgcbot.commentary)."""
        for line in self._comments.pop(battle.battle_tag, []):
            try:
                await self.ps_client.send_message(f"/vgcbotsay {line}", room=battle.battle_tag)
            except Exception:
                pass

    async def _say(self, battle: AbstractBattle, value: float) -> None:
        """Both players' chances as the network sees them (they add up to 100%, ties aside)."""
        if not self.say_win_chance:
            return
        when = "team preview" if battle.teampreview else f"turn {battle.turn}"
        me = round(100 * float(value))
        try:
            # /vgcbotsay: the local server's command for this (vgcbot.servers), as guests cannot chat in battles
            await self.ps_client.send_message(
                f"/vgcbotsay Win chance ({when}): {self.username} {me}% - {battle.opponent_username or 'you'} {100 - me}%",
                room=battle.battle_tag,
            )
        except Exception:  # chat is a nicety; never let it cost a move
            pass

    def order_for(self, battle: DoubleBattle, obs: dict, a1: int, a2: int, logp: float, value: float) -> BattleOrder:
        """The order for the network's actions (and the record of it)."""
        try:
            order = DoublesEnv.action_to_order(np.array([a1, a2]), battle, strict=True)
            ok = True
        except ValueError:
            self.fallback_orders += 1
            order = self.choose_random_doubles_move(battle)
            ok = False
        if self.record and ok:
            self._steps.setdefault(battle.battle_tag, []).append(
                {
                    "kind": "turn", "obs": obs, "a1": a1, "a2": a2, "logp": logp, "value": value,
                    "phi": potential(battle), "turn": battle.turn, "force": any(battle.force_switch),
                }
            )
        return order

    def drop_last_step(self, battle: AbstractBattle) -> None:
        """Forget the last recorded decision (the simulator refused its choice)."""
        steps = self._steps.get(battle.battle_tag)
        if steps:
            steps.pop()

    # End of battle ------------------------------------------------------------
    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        steps = self._steps.pop(battle.battle_tag, [])
        if self.record and steps:
            reward = battle_result(battle)
            label_opponent_actions(battle, steps)
            self.episodes.append(
                {"steps": steps, "reward": reward, "final_phi": potential(battle), "opponent": battle.opponent_username}
            )

    def take_episodes(self) -> list[dict]:
        out, self.episodes = self.episodes, []
        return out


class RecordingHeuristicPlayer(SimpleHeuristicsPlayer):
    """The heuristic teacher; keeps every decision of every finished battle.

    samples: dicts with obs, a1, a2, z (the result for this side) and opp
    (the opponent-action labels).
    """

    def __init__(self, *args, record: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.record = record
        self._pending: dict[str, list[dict]] = {}
        self.samples: list[dict] = []

    def choose_move(self, battle: AbstractBattle):
        order = super().choose_move(battle)
        if self.record and isinstance(battle, DoubleBattle):
            try:
                a = DoublesEnv.order_to_action(order, battle, strict=True)
            except (ValueError, AssertionError):
                return order
            if a[0] >= 0 and a[1] >= 0:
                self._pending.setdefault(battle.battle_tag, []).append(
                    {
                        "obs": encode_battle(battle), "a1": int(a[0]), "a2": int(a[1]),
                        "turn": battle.turn, "force": any(battle.force_switch),
                    }
                )
        return order

    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        steps = self._pending.pop(battle.battle_tag, [])
        if not steps:
            return
        label_opponent_actions(battle, steps)
        z = battle_result(battle)
        for s in steps:
            s["z"] = z
        self.samples += steps
