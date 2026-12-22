"""Search while playing on a local Showdown server.

The bot sees a battle only through Showdown's messages, but the counted search
(vgcbot.counted) needs the battle in pikapro, which plays Showdown's battles
exactly given the same seed, teams and choices. On a local server the bot asks for
those: /vgcbotinputlog (vgcbot.servers, the server's config) writes the battle's
input log (`>start` with the seed, `>player` with both teams, every choice so far)
to a file. From it this rebuilds the battle in pikapro, checks that it shows what
the live battle shows, and searches it:

    rebuilt = rebuild(input_log, side)       # a sim._Match at this decision
    a1, a2 = searcher.choose(rebuilt, side)   # or None: keep the network's choice

The search sees what the bot may: like in training, its copies redraw the
opponent's hidden stat spreads (and unseen back Pokémon) from its belief
(sim.respec_opponents), so knowing the input log's teams is no peek. Only on a
server where the bot is a player of the battle and connects from this machine.
"""

from __future__ import annotations

import json
import re
import time

from poke_env.data.normalize import to_id_str

from . import commentary
from .batcher import InferenceBatcher
from .counted import CountedLookahead
from .sim import ROLES, Game, SimStats, _Match, make_agent

SKIP = ("version", "version-origin", "chat", "eval", "requestlog", "requestexport", "requestteam",
        "show-openteamsheets", "inactive", "inactiveoff", "forcewin", "forcetie", "forcelose")


def parse_seed(seed):
    """Showdown's seed as pikapro takes it: 32 bytes (sodium), 4 ints (gen5) or an int."""
    if isinstance(seed, list):
        return tuple(int(x) for x in seed)
    s = str(seed)
    kind, _, rest = s.partition(",")
    if kind == "sodium":
        return bytes.fromhex(rest.ljust(64, "0"))  # Showdown pads its 16-byte seeds with zeros
    if kind == "gen5":
        v = int(rest, 16)
        return tuple((v >> (48 - 16 * i)) & 0xFFFF for i in range(4))
    if s.isdigit():
        return int(s)
    raise ValueError(f"unknown seed {seed!r}")


def parse_input_log(text: str) -> tuple[object, list[str], list[tuple[int, str]]]:
    """(seed, [p1 team, p2 team], [(side, choice), ...]) from a Showdown input log."""
    seed = None
    teams: dict[int, str] = {}
    choices: list[tuple[int, str]] = []
    for line in text.splitlines():
        if not line.startswith(">"):
            continue
        cmd, _, rest = line[1:].partition(" ")
        if cmd == "start":
            seed = parse_seed(json.loads(rest)["seed"])
        elif cmd == "player":
            who, _, data = rest.partition(" ")
            teams[ROLES.index(who)] = json.loads(data)["team"]
        elif cmd in ROLES:
            choices.append((ROLES.index(cmd), rest))
        elif cmd in SKIP:
            continue
        else:
            raise ValueError(f"input log line not understood: {line[:80]}")
    if seed is None or len(teams) != 2:
        raise ValueError("input log without >start or both >player lines")
    return seed, [teams[0], teams[1]], choices


def rebuild(text: str, agent, side: int, opponent=None) -> _Match:
    """The battle of an input log in pikapro at the point the log ends: `agent` plays
    `side` (the bot's seat), `opponent` (default: the same) the other."""
    seed, teams, choices = parse_input_log(text)
    m = _Match(Game(agent, opponent or agent), side, teams, seed, SimStats())
    for s, choice in choices:
        choice = choice.strip()
        if choice == "undo":
            continue
        if choice.startswith("team "):
            # the brought Pokémon, as the player that picked them marks them (NeuralPlayer.preview_message)
            team = list(m.feeders[s].battle.team.values())
            for i in choice[5:].split(","):
                team[int(i) - 1]._selected_in_teampreview = True
        choice = re.sub(r"\bmove recharge\b", "move 1", choice)  # Showdown logs a recharge turn by name
        # as the trainer plays a choice: Showdown accepts a few that pikapro wants spelled
        # out (a lone target, a switch by name), which sim._Match.submit fixes
        m.submit(s, "/choose " + choice, neural=False)
        m.advance()
    return m


def _view(battle) -> tuple:
    """What both battles must agree on: the turn and every active Pokémon's species and HP."""
    def side(mons):
        return tuple((p.species, round(p.current_hp_fraction, 2)) if p is not None else None for p in mons)

    return battle.turn, side(battle.active_pokemon), side(battle.opponent_active_pokemon)


def same_view(rebuilt, live) -> bool:
    return _view(rebuilt) == _view(live)


class LiveSearch:
    """Counted search for a live battle: `choose(text, live_battle)` gives the
    searched pair of actions, or None to keep the network's choice (team preview,
    forced switches, one legal option, or a rebuilt battle that does not match)."""

    def __init__(self, model, *, candidates: int = 4, opponent_options: int = 8, depth: int = 1, seed: int = 0, **kw):
        batcher = InferenceBatcher(model, greedy=True)
        self.agent = make_agent("neural", batcher, name="search")
        self.opponent = make_agent("neural", batcher, name="opponent")  # a separate seat: not searched
        self.opts = dict(candidates=candidates, opponent_options=opponent_options, depth=depth, seed=seed, **kw)
        self.searched = self.mismatched = self.changed = 0
        self.seconds = 0.0
        self.comment: list[str] = []  # the latest decision in words (vgcbot.commentary)

    def choose(self, text: str, live) -> tuple[int, int] | None:
        t0 = time.perf_counter()
        side = ROLES.index(live.player_role)
        m = rebuild(text, self.agent, side, self.opponent)
        f = m.feeders[side]
        if m.over or m.stats.fallbacks or f.pending is None or not same_view(f.battle, live):
            self.mismatched += 1
            return None
        return self._search(m, t0)

    def choose_team(self, text: str, live) -> list[int] | None:
        """The searched line-up at team preview (vgcbot.preview_search), or None: the network's."""
        self.comment = []
        side = ROLES.index(live.player_role)
        m = rebuild(text, self.agent, side, self.opponent)
        f = m.feeders[side]
        names = [[p.species for p in b.team.values()] for b in (f.battle, live)]
        if m.over or f.pending is None or not f.battle.teampreview or names[0] != names[1]:
            self.mismatched += 1
            return None
        look = CountedLookahead([self.agent], **{**self.opts, "turns": False})
        look(0, m)
        look.after()
        if look.last_preview is None:
            return None
        node, best = look.last_preview
        self.comment = commentary.preview_lines(node, best)
        return node.cands[best]

    def _search(self, m, t0: float) -> tuple[int, int] | None:
        self.comment = []
        look = CountedLookahead([self.agent], **self.opts)
        look(0, m)
        look.after()
        self.seconds += time.perf_counter() - t0
        if len(look.log) != 1:
            return None
        self.searched += 1
        self.comment = commentary.lines(m.b.turn, *look.last)
        _, first, best = look.log[-1]
        self.changed += tuple(best) != tuple(first)
        return int(best[0]), int(best[1])

    def choose_view(self, teams: list[str], live) -> tuple[int, int] | None:
        """As choose, from the battle rebuilt from the live view (vgcbot.view_rebuild):
        `teams` [p1, p2] packed, ours exact and the opponent's open team sheet."""
        from .view_rebuild import ViewRebuild, matches

        t0 = time.perf_counter()
        side = ROLES.index(live.player_role)
        vr = ViewRebuild(teams, self.agent, self.opponent, side, seed=self.searched)
        brought = None
        req = getattr(live, "last_request", None) or {}
        try:
            brought = [vr.index(side, to_id_str(p["ident"].split(": ", 1)[1])) for p in req["side"]["pokemon"]]
        except (KeyError, TypeError):
            pass
        m = vr.build(live._replay_data, brought)
        vr.sync_view(m, live)
        f = m.feeders[side]
        if m.over or f.pending is None or not matches(f.battle, live):
            self.mismatched += 1
            return None
        return self._search(m, t0)
