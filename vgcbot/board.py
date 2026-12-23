"""An analysis board, as in chess: put in a position, see the best move.

    python -m vgcbot.board            # then open http://localhost:8100

A position is a dict (`Board.from_dict`): both teams, for each side its active
Pokémon and bench, HP, status, stat stages, used items and Mega Evolutions, the
field and the turn. `build` makes a pikapro battle of it, `analyse` searches it
with vgcbot.secure and says what to play, or at team preview what to bring.

The network has only ever seen battles that were played, and reads the log (who
has been on the field, since when Trick Room is up). So the board is not written
into a fresh battle: a short quiet history is played that ends in it. Pokémon
that fainted or were seen on the bench come in first and leave as they left, a
condition with 3 of its 5 turns left started 2 turns ago, nobody's moves do
anything (pikapro's fate), and at the end everything is set to what the board says.

What it leaves out: moves used before the last turn, hazards, and effects on one
Pokémon other than Encore, Disable and Perish Song's count (Substitute, Taunt...).

A position can also be played out (`Analyst.options`, `Analyst.play`): one person gives both
sides' moves and the turn goes with average luck, so what has a chance of a half or
more happens. The position after it is the engine's own and leaves nothing out.

For studying positions. Not for use during a game against someone else.
"""

from __future__ import annotations

import itertools
import json
import random
import re
import secrets
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from . import fast as fastobs
from .belief import base_species
from .sim import FORMAT, Game, SimStats, _Match, fast_obs, make_agent, seen_species
from .view_rebuild import BOOSTS, STATUSES, _max_hp

LASTS = {"weather": 5, "terrain": 5, "trickroom": 5, "tailwind": 4, "reflect": 5, "lightscreen": 5, "auroraveil": 5}
LONGER = {"weather": 8, "terrain": 8, "reflect": 8, "lightscreen": 8, "auroraveil": 8}  # with the item for it
SIDE = ("tailwind", "reflect", "lightscreen", "auroraveil")
WEATHERS = ("sun", "rain", "sand", "snow")
TERRAINS = ("electric", "grassy", "misty", "psychic")


class BoardError(ValueError):
    """A position that cannot be, in words for the person who put it in."""


@dataclass
class Mon:
    hp: float = 100.0  # percent; 0: fainted
    status: str = ""
    boosts: dict = field(default_factory=dict)
    item: bool = True  # it still has its item
    mega: bool = False
    seen: bool = False  # on the bench: has been on the field
    fresh: bool = False  # came in since the last turn began (Fake Out works)
    last: int | None = None  # on the field: the move it used last turn (0-3), if known
    encore: tuple | None = None  # on the field: (the move it is locked into, turns left)
    disable: tuple | None = None  # the same for Disable
    perish: int = 0  # Perish Song's count: 3, 2 or 1 (0: none)


@dataclass
class Side:
    team: str  # packed
    active: list  # two team indices; None: an empty slot
    bench: list  # team indices of the others brought; for the opponent only the ones known
    mons: dict = field(default_factory=dict)  # team index -> Mon
    conditions: dict = field(default_factory=dict)  # of SIDE: turns left

    def mon(self, i: int) -> Mon:
        return self.mons.setdefault(i, Mon())


@dataclass
class Board:
    sides: list  # [ours, theirs]
    turn: int = 1
    weather: tuple = (None, 0)
    terrain: tuple = (None, 0)
    trickroom: int = 0

    @property
    def preview(self) -> bool:
        return all(a is None for s in self.sides for a in s.active)

    @classmethod
    def from_dict(cls, d: dict) -> "Board":
        try:
            sides = []
            for s in d["sides"]:
                mons = {int(k): Mon(hp=float(v.get("hp", 100)), status=v.get("status") or "",
                                    boosts={b: int(n) for b, n in (v.get("boosts") or {}).items() if int(n)},
                                    **{k2: bool(v[k2]) for k2 in ("item", "mega", "seen", "fresh") if k2 in v},
                                    last=None if v.get("last") in (None, "") else int(v["last"]),
                                    perish=int(v.get("perish") or 0),
                                    **{k2: (int(v[k2][0]), int(v[k2][1])) for k2 in ("encore", "disable")
                                       if v.get(k2) and v[k2][0] not in (None, "")})
                        for k, v in (s.get("mons") or {}).items()}
                num = lambda x: None if x in (None, "") else int(x)  # noqa: E731
                active = ([num(x) for x in s.get("active") or []] + [None, None])[:2]
                sides.append(Side(pack(s["team"]), active, [int(x) for x in s.get("bench") or [] if x not in (None, "")], mons,
                                  {k: int(v) for k, v in (s.get("conditions") or {}).items() if int(v or 0)}))
            timed = lambda v: ((v[0] or None), int(v[1] or 0)) if v and v[0] else (None, 0)  # noqa: E731
            b = cls(sides, int(d.get("turn") or 1), timed(d.get("weather")), timed(d.get("terrain")), int(d.get("trickroom") or 0))
        except (KeyError, TypeError, AttributeError, IndexError) as e:
            raise BoardError(f"I can't read this board ({type(e).__name__}: {e})") from e
        except ValueError as e:
            raise e if isinstance(e, BoardError) else BoardError(f"I can't read this board ({e})") from e
        if len(b.sides) != 2:
            raise BoardError("A board has two sides.")
        b.check()
        return b

    def check(self) -> None:
        if self.preview:
            return
        for s, who in zip(self.sides, ("Your side", "The opponent")):
            names = species(s.team)
            out = [i for i in s.active if i is not None]
            brought = out + s.bench
            if any(not 0 <= i < len(names) for i in brought):
                raise BoardError(f"{who} has a Pokémon that is not on its team.")
            if len(set(brought)) != len(brought):
                raise BoardError(f"{who} has the same Pokémon in two places.")
            if len(brought) > 4:
                raise BoardError(f"{who} has more than four Pokémon in this battle.")
            if not out:
                raise BoardError(f"{who} has no Pokémon on the field.")
            if who == "Your side" and len(brought) < min(4, len(names)):
                raise BoardError("Your side needs all four Pokémon you brought; mark the ones that fainted.")
            for i in brought:
                m = s.mon(i)
                if not 0 <= m.hp <= 100:
                    raise BoardError(f"{names[i]}'s HP is not between 0 and 100%.")
                if m.last is not None and not 0 <= m.last < len(moves(s.team, i)):
                    raise BoardError(f"{names[i]} does not have that move.")
                for what, x, most in (("Encore", m.encore, 3), ("Disable", m.disable, 4)):
                    if x and not (0 <= x[0] < len(moves(s.team, i)) and 1 <= x[1] <= most):
                        raise BoardError(f"{names[i]}: {what} needs one of its moves and 1 to {most} turns left.")
                    if x and m.fresh:
                        raise BoardError(f"{names[i]} just came in, so {what} can't be on it.")
                if m.encore and m.disable and m.encore[0] == m.disable[0]:
                    raise BoardError(f"{names[i]} can't have the same move encored and disabled.")
                if not 0 <= m.perish <= 3:
                    raise BoardError("Perish Song's count is 3, 2 or 1.")
                if m.fresh and m.mega and i in out:
                    raise BoardError(f"{names[i]} can't be both Mega Evolved and just in on this board; leave out one.")
                if m.status and m.status not in STATUSES:
                    raise BoardError(f"I don't know the status {m.status}.")
                if any(k not in BOOSTS or not -6 <= v <= 6 for k, v in m.boosts.items()):
                    raise BoardError(f"{names[i]}'s stat stages must be between -6 and +6.")
            if any(s.mon(i).hp == 0 for i in out):
                raise BoardError(f"{who} has a fainted Pokémon on the field; put it on the bench.")
            if None in s.active:
                alive = [i for i in s.bench if s.mon(i).hp > 0]
                if alive or len(brought) < 4:
                    raise BoardError(f"{who} has an empty slot, but may still have a Pokémon to send in.")
            if sum(s.mon(i).mega for i in brought) > 1:
                raise BoardError(f"{who} has Mega Evolved twice.")
            left = sum(s.mon(i).hp == 0 or s.mon(i).seen for i in s.bench)
            if self.turn > 1 and sum(s.mon(i).fresh for i in out) > left:
                raise BoardError(f"{who} has a Pokémon that just came in, but nobody on the bench who left the field: "
                                 "mark the one it came in for as seen or fainted.")
            for k, v in s.conditions.items():
                if k not in SIDE or not 0 <= v <= LONGER.get(k, LASTS[k]):
                    raise BoardError(f"{who}: {k} can't have {v} turns left.")
        for name, (what, left), known in (("weather", self.weather, WEATHERS), ("terrain", self.terrain, TERRAINS)):
            if what is not None and (what not in known or not 1 <= left <= LONGER[name]):
                raise BoardError(f"The {name} can't be {what} with {left} turns left.")
        if not 0 <= self.trickroom <= 5:
            raise BoardError("Trick Room lasts at most 5 turns.")
        if not 1 <= self.turn <= 50:
            raise BoardError("The turn must be between 1 and 50.")


def packed(team: str) -> str:
    """A team as Showdown exports it (also a backup of one team, with its header), or packed already, as a
    packed team."""
    from poke_env.teambuilder import ConstantTeambuilder

    team = "\n".join(x.rstrip() for x in team.replace("\ufeff", "").splitlines()).strip()
    if "|" in team and "\n" not in team:
        return re.sub(r"^[a-z0-9]*\][^|\]]*\|(?=[^|]*\|[^|]*\|[^|]*\|)", "", team) if re.match(r"gen\d", team) else team
    headers = re.findall(r"^===.*===$", team, re.M)
    if len(headers) > 1:
        raise BoardError("There is more than one team here; paste one at a time.")
    team = re.sub(r"^===.*===$", "", team, flags=re.M).strip()
    if not team:
        raise BoardError("There is no team here.")
    try:
        return ConstantTeambuilder(re.sub(r"\n{3,}", "\n\n", team)).yield_team()
    except Exception as e:
        raise BoardError("I can't read this team. Copy it from Showdown's teambuilder with Import/Export.") from e


def pack(team: str) -> str:
    """`packed`, as a team pikapro can play, with names as they are written."""
    import pikapro

    out = packed(team)
    try:
        if "champions" in FORMAT:
            out = stat_points(out)
        b = pikapro.Battle(FORMAT, [out, out], seed=0)
    except Exception as e:
        raise BoardError(f"This team can't be played: {e}") from e
    # names as they are written ("Choice Scarf"), not as an export packs ("choicescarf"), and no nicknames
    mons = [m.split("|") for m in out.split("]")]
    for q in b.state().sides[0].team:
        f = mons[q.id]
        f[0], f[1], f[2] = str(q.species), "", str(q.item) if q.item is not None else ""
        f[4] = ",".join(str(getattr(v, "move", getattr(v, "id", v))) for v in q.moves)
    return "]".join("|".join(f) for f in mons)


def old_evs(team: str) -> bool:
    """Whether a packed team is written with EVs (up to 252), not Champions' stat points (up to 32)."""
    return any(int(x or 0) > 32 for m in team.split("]") for x in m.split("|")[6].split(","))


def stat_points(team: str) -> str:
    """A packed team as Champions counts: EVs as stat points (252 is 32, 4 is 1), and no IVs."""
    old, mons = old_evs(team), [m.split("|") for m in team.split("]")]
    for f in mons:
        if old:
            f[6] = ",".join(str((int(x or 0) + 4) // 8 or "") for x in f[6].split(","))
        f[8] = ""
    return "]".join("|".join(f) for f in mons)


def species(team: str) -> list[str]:
    return [f[1] or f[0] for f in (m.split("|") for m in team.split("]"))]


def moves(team: str, i: int) -> list[str]:
    return [x for x in team.split("]")[i].split("|")[4].split(",") if x]


# ------------------------------------------------------------------ the history
def _script(side: Side, later: bool) -> tuple[list[list[int]], list[dict[int, tuple]], int]:
    """How a side's two slots get to the board: the Pokémon that stand in each slot in order, what
    happens there per turn (("mega" | "switch" | "faint"), Pokémon), and the first turn on
    which the board can stand. later: it is not the first turn."""
    gone = [i for i in side.bench if side.mon(i).hp == 0]
    back = [i for i in side.bench if side.mon(i).hp > 0 and (side.mon(i).seen or side.mon(i).mega)]
    seq: list[list[int]] = [[], []]
    empty = next((k for k in (0, 1) if side.active[k] is None), None)
    if empty is not None:
        seq[empty].append(gone.pop())
    first = 0 if empty is None else 1 - empty
    # a slot whose Pokémon just came in needs one that left before it
    order = sorted((0, 1), key=lambda k: (not (side.active[k] is not None and side.mon(side.active[k]).fresh), k != first))
    for n, i in enumerate(gone + back):
        seq[order[n % 2]].append(i)
    if empty is not None and len(seq[empty]) > 1:
        seq[empty].reverse()
    plans: list[dict[int, tuple]] = []
    ready = 1
    for k in (0, 1):
        t, plan = 1, {}
        for i in seq[k]:
            if side.mon(i).mega:
                plan[t] = ("mega", i)
                t += 1
            plan[t] = ("faint" if side.mon(i).hp == 0 else "switch", i)
            t += 1
        a = side.active[k]
        if a is not None and side.mon(a).mega:
            plan[t] = ("mega", a)
            t += 1
        elif a is not None and later and not side.mon(a).fresh:
            t += 1  # it has been in for a turn
        plans.append(plan)
        ready = max(ready, t)
    return seq, plans, ready


def _late(side: Side, plans, seq, turn: int) -> None:
    """Moves a slot's last change to the turn before the board: a Pokémon that just came in, and
    the faint that leaves a slot empty (before the others are out, someone could still replace it)."""
    for k in (0, 1):
        a = side.active[k]
        if a is not None and side.mon(a).mega or not plans[k]:
            continue
        if a is None or side.mon(a).fresh:
            last = max(plans[k])
            plans[k][turn - 1] = plans[k].pop(last)


def build(board: Board, agent, opponent, seed: int = 0, begin: bool = False) -> _Match:
    """The battle that shows `board`, with its first side to decide as p1.

    begin: the start of a battle: only who leads counts, and their abilities (Intimidate,
    weather) do what they do."""
    rng = random.Random(seed)
    m = _Match(Game(agent, opponent), 0, [s.team for s in board.sides], rng.randrange(2**62), SimStats())
    if board.preview:
        return m
    later = board.turn > 1 or any(s.mon(i).hp == 0 or s.mon(i).seen for s in board.sides for i in s.bench)
    scripts = [_script(s, later) for s in board.sides]
    timed = {("weather", None): board.weather[1], ("terrain", None): board.terrain[1], ("trickroom", None): board.trickroom}
    timed |= {(c, s): v for s in (0, 1) for c, v in board.sides[s].conditions.items()}
    lasts = {k: LONGER[k[0]] if v > LASTS[k[0]] else LASTS[k[0]] for k, v in timed.items() if v}
    ago = {k: n - timed[k] for k, n in lasts.items()}
    turn = max([board.turn, *(x[2] for x in scripts), *(1 + a for a in ago.values())])
    for s in (0, 1):
        _late(board.sides[s], scripts[s][1], scripts[s][0], turn)
        side = board.sides[s]
        lead = [scripts[s][0][k][0] if scripts[s][0][k] else side.active[k] for k in (0, 1)]
        order = lead + [i for i in [*side.active, *side.bench] if i is not None and i not in lead]
        rest = [i for i in range(len(species(side.team))) if i not in order]
        rng.shuffle(rest)  # the opponent's unknown back: the search guesses it anew
        if s == 0:
            for i in (order + rest)[:4]:  # as the player that picked them marks them
                list(m.feeders[s].battle.team.values())[i]._selected_in_teampreview = True
        m.b.submit(s, "team " + ", ".join(str(i + 1) for i in (order + rest)[:4]))
    m.resolved = True
    m.advance()
    if begin:
        return m

    def start(t: int) -> None:
        for key, n in lasts.items():
            if turn - ago[key] == t:
                _condition(m, board, key, n)

    for t in range(1, turn):
        start(t)
        _quiet_turn(m, board, scripts, t, last=t == turn - 1)
        if m.b.over or m.b.turn != t + 1:
            raise BoardError("I can't get to this position in a battle.")
    start(turn)
    _finish(m, board)
    return m


def _condition(m: _Match, board: Board, key: tuple, turns: int) -> None:
    name, side = key
    if name == "weather":
        m.b.set_weather(board.weather[0] if turns else None, turns)
    elif name == "terrain":
        m.b.set_terrain(board.terrain[0] if turns else None, turns)
    elif name == "trickroom":
        m.b.set_trick_room(turns)
    else:
        m.b.set_side_condition(side, name, turns)


def _show(m: _Match, side: int, i: int, mon: Mon) -> None:
    eng = next((x for x in m.b.state().sides[side].team if x.id == i), None)
    if eng is None or eng.hp == 0:
        return
    kw = {} if mon.item else {"item": ""}
    if mon.item and eng.item is None and (own := m.teams[side].split("]")[i].split("|")[2]):
        kw["item"] = own
    m.b.show_mon(side, i, hp=max(1, round(mon.hp / 100 * _max_hp(eng))), status=mon.status,
                 boosts=[int(mon.boosts.get(k, 0)) for k in BOOSTS], **kw)


def _place(m: _Match, side: int, i: int) -> int:
    return next(k for k, x in enumerate(m.b.state().sides[side].team) if x.id == i)


def _quiet_turn(m: _Match, board: Board, scripts, t: int, last: bool) -> None:
    m.b.set_fate([[2] * 6] * 2)
    now = [[scripts[s][1][k].get(t) for k in (0, 1)] for s in (0, 1)]
    doom = [[False] * 6, [False] * 6]
    acts = [[255] * 6, [255] * 6]  # they did something, but what it was is not on the board
    try:
        for s in (0, 1):
            side, req = board.sides[s], json.loads(m.b.request_json(s))
            for slot, x in enumerate(m.b.state().sides[s].active):  # nothing on the way hurts them
                if x is None or slot > 1:
                    continue
                i = m.b.state().sides[s].team[x].id
                act = now[s][slot]
                if last and i in side.active and side.mon(i).last is not None:
                    acts[s][i] = side.mon(i).last + 1
                if act and act[0] == "faint":
                    doom[s][i] = True
                    if not side.mon(i).item:
                        m.b.show_mon(s, i, item="")
                elif act and act[0] == "switch":
                    _show(m, s, i, side.mon(i))
                else:
                    m.b.show_mon(s, i, hp=60000, status="")
            m.b.set_fate_doom(doom)  # before the last choice, which plays the turn
            m.b.set_fate_act(acts)
            per = [_options(m, s, slot, now[s][slot], scripts[s][0][slot], board.sides[s].active[slot], req) for slot in (0, 1)]
            _submit(m, s, per)
        for _ in range(4):
            m.advance()
            asked = [s for s in (0, 1) if not m.b.over and m.b.request_kind(s) == "force_switch"]
            if not asked:
                break
            for s in asked:
                need = json.loads(m.b.request_json(s)).get("forceSwitch", [False, False])
                per = []
                for slot in (0, 1):
                    nxt = _next(now[s][slot], scripts[s][0][slot], board.sides[s].active[slot]) if need[slot] else None
                    per.append(["pass"] if nxt is None else [f"switch {_place(m, s, nxt) + 1}"])
                _submit(m, s, per)
    finally:
        m.b.set_fate(None)
    for s in (0, 1):
        for act in now[s]:
            if act and act[0] == "faint" and any(x.id == act[1] and x.hp > 0 for x in m.b.state().sides[s].team):
                raise BoardError(f"I can't make {species(m.teams[s])[act[1]]} faint on this board.")


def _next(act, seq: list[int], final) -> int | None:
    if act is None or act[0] == "mega":
        return None
    at = seq.index(act[1]) + 1
    return seq[at] if at < len(seq) else final


def _options(m: _Match, s: int, slot: int, act, seq, final, req: dict) -> list[str]:
    if m.b.state().sides[s].active[slot] is None:
        return ["pass"]
    if act and act[0] == "switch":
        return [f"switch {_place(m, s, _next(act, seq, final)) + 1}"]
    end = " mega" if act and act[0] == "mega" else ""
    n = len(req["active"][slot].get("moves", []))
    return [f"move {k + 1}{to}{end}" for k in range(n) for to in ("", " 1", " 2", " -1", " -2")]


def _submit(m: _Match, s: int, per: list[list[str]]) -> None:
    for combo in itertools.islice(itertools.product(*per), 400):
        try:
            m.resolved |= bool(m.b.submit(s, ", ".join(combo)))
            return
        except ValueError:
            continue
    raise BoardError("I can't get to this position in a battle (is a Pokémon trapped, or does it not hold its Mega Stone?).")


def _finish(m: _Match, board: Board) -> None:
    timed = {("weather", None): board.weather[1], ("terrain", None): board.terrain[1], ("trickroom", None): board.trickroom}
    timed |= {(c, s): board.sides[s].conditions.get(c, 0) for s in (0, 1) for c in SIDE}
    for key, left in timed.items():
        _condition(m, board, key, left)
    for s, side in enumerate(board.sides):
        for i in [x for x in side.active if x is not None] + side.bench:
            _show(m, s, i, side.mon(i))
        for i in [x for x in side.active if x is not None]:
            mon = side.mon(i)
            for what, x in (("encore", mon.encore), ("disable", mon.disable), ("perishsong", (None, mon.perish))):
                if x and x[1]:
                    m.b.set_volatile(s, i, what, x[1], x[0])
    m._update()
    m._requests()
    m._owed()


def _move_names(mon) -> list[str]:
    return [str(getattr(v, "move", getattr(v, "id", v))) for v in mon.moves]


def to_dict(m: _Match, hidden=()) -> dict:
    """The board of a battle (Board.from_dict's form); hidden: the opponent's brought Pokémon, by team
    index, that are only the engine's guess."""
    st, sides = m.b.state(), []
    for s in (0, 1):
        x, shown = st.sides[s], seen_species(m, 1 - s)
        act = [x.team[p].id if p is not None and x.team[p].hp > 0 else None for p in x.active[:2]]
        mons = {}
        for q in x.team:
            if s == 1 and q.id in hidden:
                continue
            on, names, c = q.id in act, _move_names(q), q.volatile_counters
            lock = lambda move, n: [names.index(str(move)), n] if on and n and str(move) in names else None  # noqa: E731
            hp = 100 * q.hp / _max_hp(q)
            mons[q.id] = {
                "hp": round(hp, 1) or (0.1 if q.hp else 0), "mega": "-Mega" in str(q.species),
                "status": _STATUS.get(str(getattr(q.status, "_variant", q.status)), "") if q.hp else "",
                "boosts": {b: getattr(q.boosts, b) for b in BOOSTS if getattr(q.boosts, b)} if on else {},
                "item": q.item is not None or not m.teams[s].split("]")[q.id].split("|")[2],
                "seen": base_species(q.species) in shown, "fresh": on and q.active_turns == 1 and m.b.turn > 1,
                "last": names.index(str(q.last_move)) if on and q.active_turns > 1 and str(q.last_move) in names else None,
                "encore": lock(c.encore_move, c.encore), "disable": lock(c.disable_move, c.disable),
                "perish": c.perish_song if on else 0}
        c = x.conditions
        sides.append({"team": m.teams[s], "active": act, "bench": [i for i in mons if i not in act], "mons": mons,
                      "conditions": {"tailwind": c.tailwind, "reflect": c.reflect, "lightscreen": c.light_screen,
                                     "auroraveil": c.aurora_veil}})
    f = st.field
    low = lambda v: str(v).lower() if v and str(v).lower() in WEATHERS + TERRAINS else None  # noqa: E731
    return {"sides": sides, "turn": m.b.turn, "weather": [low(f.weather), f.weather_turns],
            "terrain": [low(f.terrain), f.terrain_turns], "trickroom": f.trick_room_turns}


_STATUS = {"Burn": "brn", "Paralysis": "par", "Poison": "psn", "Toxic": "tox", "Sleep": "slp", "Freeze": "frz"}


# ------------------------------------------------------------------ what happened, in words
_STATS = {"atk": "Attack", "def": "Defense", "spa": "Sp. Atk", "spd": "Sp. Def", "spe": "Speed", "accuracy": "accuracy", "evasion": "evasion"}
_SAID = {"brn": "burned", "par": "paralysed", "psn": "poisoned", "tox": "badly poisoned", "slp": "asleep", "frz": "frozen"}
_WEATHER = {"RainDance": "rain", "SunnyDay": "sun", "Sandstorm": "a sandstorm", "Snow": "snow", "Snowscape": "snow"}


def tell(lines: list[str]) -> list[str]:
    """The log of a turn as short sentences."""
    out, extra = [], {}

    def who(x: str) -> str:
        return ("Your " if x.startswith("p1") else "Their ") + x.split(": ", 1)[-1]

    def low(x: str) -> str:
        w = who(x)
        return w[0].lower() + w[1:]

    def effect(x: str) -> str:
        return x.split(": ", 1)[-1]

    def hp(x: str) -> str:
        v = x.split(" ")[0]
        if "/" not in v:
            return "0%"
        a, b = v.split("/")
        return f"{max(1, round(100 * int(a) / int(b)))}%"

    for line in lines:
        p = line.split("|")[1:]
        if len(p) < 2:
            continue
        tag, a = p[0], p[1]
        source = next((effect(x[7:]) for x in p[2:] if x.startswith("[from] ")), "")
        by = f" ({source})" if source else ""
        if tag == "move":
            target = f" on {low(p[3])}" if len(p) > 3 and p[3][:1] == "p" and p[3] != a else ""
            out.append(f"{who(a)} used {p[2]}{target}.")
        elif tag in ("switch", "drag"):
            out.append(f"{who(a)} came in ({hp(p[3])}).")
        elif tag == "-mega":
            out.append(f"{who(a)} Mega Evolved.")
        elif tag == "cant":
            out.append(f"{who(a)} could not move ({ {**_SAID, 'flinch': 'flinched'}.get(p[2], effect(p[2]))}).")
        elif tag in ("-supereffective", "-resisted", "-crit"):
            extra.setdefault(a, []).append({"-supereffective": "super effective", "-resisted": "not very effective", "-crit": "critical hit"}[tag])
        elif tag in ("-damage", "-heal", "-sethp"):
            notes = extra.pop(a, []) + ([source] if source else [])
            out.append(f"{who(a)} {'went' if tag == '-damage' else 'healed'} to {hp(p[2])}" + (f" ({', '.join(notes)})" if notes else "") + ".")
        elif tag == "faint":
            out.append(f"{who(a)} fainted.")
        elif tag in ("-boost", "-unboost") and p[3] != "0":
            out.append(f"{who(a)}: {_STATS.get(p[2], p[2])} {'+' if tag == '-boost' else '-'}{p[3]}{by}.")
        elif tag == "-setboost":
            out.append(f"{who(a)}: {_STATS.get(p[2], p[2])} is now {p[3]}{by}.")
        elif tag in ("-status", "-curestatus"):
            out.append(f"{who(a)} is {'no longer ' if tag == '-curestatus' else ''}{_SAID.get(p[2], p[2])}{by}.")
        elif tag == "-weather":
            if "[upkeep]" not in p:
                out.append("The weather cleared." if a == "none" else f"The weather is now {_WEATHER.get(a, a)}{by}.")
        elif tag in ("-fieldstart", "-fieldend", "-fieldactivate"):
            out.append(f"{effect(a)} {'ended' if tag == '-fieldend' else 'started'}.")
        elif tag in ("-sidestart", "-sideend"):
            side = "your" if a.startswith("p1") else "their"
            out.append(f"{effect(p[2])} {'started on' if tag == '-sidestart' else 'ended on'} {side} side.")
        elif tag == "-start":
            if p[2].startswith("perish"):
                if "[silent]" not in p:
                    out.append(f"{who(a)}: Perish count {p[2][6:]}.")
            else:
                move = f" ({p[3]})" if len(p) > 3 and not p[3].startswith("[") else ""
                out.append(f"{who(a)}: {effect(p[2])}{move} started.")
        elif tag == "-end":
            out.append(f"{who(a)}: {effect(p[2])} ended.")
        elif tag == "-singleturn":
            out.append(f"{who(a)}: {effect(p[2])}.")
        elif tag == "-activate" and a[:1] == "p" and len(p) > 2:
            out.append(f"{who(a)}: {effect(p[2])}.")
        elif tag == "-ability":
            out.append(f"{who(a)}'s {p[2]}.")
        elif tag == "-item":
            out.append(f"{who(a)}'s item: {p[2]}{by}.")
        elif tag == "-enditem":
            out.append(f"{who(a)} no longer has its {p[2]}{by}.")
        elif tag == "-prepare":
            out.append(f"{who(a)} is charging {p[2]}.")
        elif tag == "-immune":
            out.append(f"{who(a)} is immune{by}.")
        elif tag == "-miss":
            out.append(f"{who(a)} missed.")
        elif tag == "-fail":
            out.append("But it failed." if out and " used " in out[-1] else f"It failed on {low(a)}.")
    return out


# ------------------------------------------------------------------ the search
class Gone(BoardError):
    """A played-out position this program no longer has."""


@dataclass
class Position:
    """A battle being played out."""
    m: _Match  # both seats read the engine
    hidden: set  # the opponent's brought Pokémon (team indices) that nobody chose: the engine's guess


class Analyst:
    """Analyses boards with one network. `analyse(dict)` -> what the page shows."""

    KEEP = 500  # played-out positions, to step back to

    def __init__(self, model):
        from .batcher import InferenceBatcher

        batcher = InferenceBatcher(model, greedy=True)
        self.me = make_agent("neural", batcher, name="me")
        self.them = make_agent("neural", batcher, name="them")
        self.lock = threading.Lock()
        self.positions: OrderedDict[str, Position] = OrderedDict()

    def _keep(self, p: Position) -> str:
        key = secrets.token_hex(8)
        self.positions[key] = p
        while len(self.positions) > self.KEEP:
            self.positions.popitem(last=False)
        return key

    def _at(self, key) -> Position:
        p = self.positions.get(key) if isinstance(key, str) else None
        if p is None:
            raise Gone("I no longer have this position.")
        self.positions.move_to_end(key)
        return p

    # -------- playing out
    def options(self, d: dict, seed: int = 0) -> dict:
        """What both sides can do on a board (or in a kept position, d["pos"])."""
        with self.lock:
            if d.get("pos"):
                return self._shown(d["pos"], self._at(d["pos"]))
            board = Board.from_dict(d)
            if board.preview:
                raise BoardError("Put two Pokémon of each side on the field first.")
            begin = bool(d.get("begin"))
            if begin and board.turn != 1:
                raise BoardError("A battle begins on turn 1.")
            m = build(board, self.me, self.them, seed, begin=begin).fork(seed=seed, fast=True)
            known = {i for i in board.sides[1].active if i is not None} | set(board.sides[1].bench)
            p = Position(m, {q.id for q in m.b.state().sides[1].team} - known)
            return {**self._shown(self._keep(p), p), "log": tell(m.b.log("omniscient", 0)) if begin else []}

    def _shown(self, key: str, p: Position) -> dict:
        m, sides = p.m, []
        for s in (0, 1):
            if m.b.over or m.b.request_kind(s) == "wait":
                sides.append(None)
                continue
            sides.append([[{"id": a, "label": label} for a, label in x] for x in self._actions(p, s)])
        kind = "over" if m.b.over else "move" if m.b.request_kind(0) == "move" or m.b.request_kind(1) == "move" else "replace"
        return {"pos": key, "kind": kind, "winner": m.b.winner if m.b.over else None, "options": sides, "board": to_dict(m, p.hidden)}

    def _actions(self, p: Position, s: int) -> list[list[tuple[int, str]]]:
        """Per slot: the actions (vgcbot.actions) and what they are."""
        from . import commentary

        obs, names, out = fast_obs(p.m, s), species(p.m.teams[s]), []
        brought = {q.id for q in p.m.b.state().sides[s].team}
        for slot in (0, 1):
            acts = [int(a) for a in np.flatnonzero(obs["mask"][slot])]
            who = commentary._active(obs, False, slot)
            who = "" if who == "?" else who + " "
            row = [(a, (commentary.action(obs, a, slot, hide=False) or "Nothing")) for a in acts if not 1 <= a <= 6]
            to = {a - 1 for a in acts if 1 <= a <= 6}
            if s == 1 and to & p.hidden:  # anyone not seen yet can be the one in the back
                to |= {i for i in range(len(names)) if i not in brought}
            row += [(i + 1, f"{who}switches to {names[i]}" if who else f"{names[i]} comes in")
                    for i in sorted(to)]
            out.append(row)
        return out

    def play(self, d: dict, seed: int = 0) -> dict:
        """Plays a turn (or sends in replacements) from the position d["pos"] with d["choices"], per side
        its two actions, and average luck."""
        with self.lock:
            old = self._at(d.get("pos"))
            if old.m.b.over:
                raise BoardError("This battle is over.")
            p = Position(old.m.fork(seed=seed, fast=True), set(old.hidden))
            m, start = p.m, old.m.b.event_count
            texts = {}
            for s in (0, 1):
                if m.b.request_kind(s) == "wait":
                    continue
                try:
                    acts = [int(x) for x in d["choices"][s]]
                    can = [{a for a, _ in row} for row in self._actions(p, s)]
                    ok = len(acts) == 2 and all(a in c for a, c in zip(acts, can))
                except (KeyError, IndexError, TypeError, ValueError):
                    ok = False
                if not ok:
                    raise BoardError(f"Choose what {'the opponent does' if s else 'you do'} with both Pokémon.")
                if s == 1:
                    self._bring(p, [a - 1 for a in acts if 1 <= a <= 6])
                texts[s] = fastobs.choice(fast_obs(m, s), *acts)
            m.b.set_average(True)
            try:
                for s, text in texts.items():
                    m.b.submit(s, text)
            except ValueError as e:
                raise BoardError(f"{'The opponent' if s else 'You'} can't do these two things together.") from e
            finally:
                m.b.set_average(False)
            m.resolved = True
            m.advance()
            return {**self._shown(self._keep(p), p), "log": tell(m.b.log("omniscient", start))}

    def _bring(self, p: Position, chosen: list[int]) -> None:
        """The opponent's switch-ins, also those the engine did not guess to be in the back."""
        for i in chosen:
            if i in {q.id for q in p.m.b.state().sides[1].team}:
                p.hidden.discard(i)
                continue
            out = next((h for h in sorted(p.hidden) if h not in chosen), None)
            if out is None or not p.m.b.swap_member(1, out, i):
                raise BoardError("The opponent already showed the four Pokémon it brought.")
            p.hidden.discard(out)

    # -------- the best move
    def analyse(self, d: dict, seed: int = 0) -> dict:
        """d: a board, or {"pos": a kept position}; "side": 1 for the opponent's best move."""
        side = 1 if d.get("side") == 1 else 0
        with self.lock:
            if d.get("pos"):
                m = self._at(d["pos"]).m.fork(seed=seed, fast=True)
                if m.b.over or m.b.request_kind(side) != "move":
                    raise BoardError("The battle is over." if m.b.over else "Send in the replacements first.")
                return self._turn(m, seed, side)
            board = Board.from_dict(d)
            m = build(board, self.me, self.them, seed)
            return self._preview(m, seed, side) if board.preview else self._turn(m, seed, side)

    def _preview(self, m: _Match, seed: int, side: int) -> dict:
        from . import commentary
        from .counted import CountedLookahead

        look = CountedLookahead([m.agents[side]], preview={}, turns=False, seed=seed)
        look(0, m)
        look.after()
        n, best = look.last_preview
        moves = [{"move": commentary.lineup(n.obs, c), "play": float(i == best), "first": float(n.prior[i]), "win": float(n.scores[i])}
                 for i, c in enumerate(n.cands)]
        moves.sort(key=lambda x: (-x["play"], -x["win"]))
        return {"kind": "preview", "turn": 0, "side": side, "win": float(n.scores[best]), "moves": moves,
                "answers": [{"move": commentary.lineup(n.opp_obs, c), "weight": float(p)} for c, p in n.opp[:5]]}

    def _turn(self, m: _Match, seed: int, side: int) -> dict:
        from . import commentary
        from .counted import CountedLookahead, Secure

        look = CountedLookahead([m.agents[side]], secure=Secure(), seed=seed)
        look(0, m)
        look.after()
        if look.last is None:
            return {"kind": "turn", "turn": m.b.turn, "side": side, "win": None, "moves": [], "answers": [],
                    "note": "There is only one thing to do here."}
        n, _ = look.last
        acts = lambda c: [int(a) for a in c]  # noqa: E731
        moves = [{"move": commentary.pair(n.obs, c, hide=False), "actions": acts(c), "play": float(n.mix[i]), "first": float(n.prior[i]),
                  "win": float(n.scores[i])} for i, c in enumerate(n.cands)]
        moves.sort(key=lambda x: (-x["play"], -x["win"]))
        return {"kind": "turn", "turn": m.b.turn, "side": side, "win": n.value, "moves": moves,
                "answers": [{"move": commentary.pair(n.opp_obs, c, hide=False), "actions": acts(c), "weight": float(p)} for c, p in n.opp[:5]]}


if __name__ == "__main__":
    from .board_server import main

    main()
