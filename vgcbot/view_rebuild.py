"""Rebuild a battle in pikapro from what a player sees: no seed, no hidden sets.

On a server that does not hand out the battle's input log (public Showdown,
vgc.bot) the bot only has its view: the protocol messages, its own team, the
opponent's open team sheet, the opponent's HP in percent. This rebuilds a battle
the counted search (vgcbot.counted) can play from:

1. Both teams: ours exactly, the opponent's from its open team sheet (its stat
   points unknown: the search redraws them from its belief anyway, as in
   training, sim.respec_opponents).
2. Team preview: the leads and the Pokémon seen so far; an unseen back Pokémon
   is a placeholder that the search's guess_back replaces.
3. Every finished turn is played again with the choices the log shows (a slot
   whose choice the log does not show, e.g. it flinched, plays a filler), under
   a fate (pikapro's set_fate) that knocks out exactly the Pokémon that fainted.
   Switch-ins after a move or a faint are the ones the log shows.
4. The dice were not the real battle's, so after every turn, and at the end,
   HP, status, stat stages and items are set to what the view shows
   (pikapro's Battle.patch), and both seats' poke-env battles are given them.

Then `matches(rebuilt, live)` checks the rebuilt battle against the live view.
What cannot be set this way (a field effect, a volatile the real battle has but
the replay missed) shows up there or is a small error the search lives with.
"""

from __future__ import annotations

import itertools
import json
import random

from poke_env.data.normalize import to_id_str

from .sim import ROLES, Game, SimStats, _Match

STATUSES = {"brn", "par", "psn", "tox", "slp", "frz"}
BOOSTS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")


def _ident(s: str) -> tuple[int, int | None, str]:
    """'p2a: Name' -> (side, slot or None, name id)."""
    who, _, name = s.partition(": ")
    side = ROLES.index(who[:2])
    slot = "ab".index(who[2]) if len(who) > 2 and who[2] in "ab" else None
    return side, slot, to_id_str(name)


def _names(packed: str) -> list[str]:
    """The name (nickname, else species) id of each Pokémon of a packed team."""
    out = []
    for mon in packed.split("]"):
        f = mon.split("|")
        out.append(to_id_str(f[0] or f[1]))
    return out


def _hp(cond: str) -> tuple[int, int, str] | None:
    """'35/157 par' -> (35, 157, 'par'); '0 fnt' -> (0, 1, 'fnt')."""
    parts = cond.split()
    if not parts:
        return None
    if parts[0] == "0":
        return 0, 1, "fnt"
    num, _, den = parts[0].partition("/")
    try:
        return int(num), int(den or 100), parts[1] if len(parts) > 1 else ""
    except ValueError:
        return None


def turns_of(messages) -> dict[int, list[list[str]]]:
    """Protocol messages split by turn: 0 the leads, n the events of turn n."""
    out: dict[int, list[list[str]]] = {}
    turn = None
    for m in messages:
        if len(m) < 2:
            continue
        if m[1] == "start":
            turn = 0
            out[0] = []
            continue
        if turn is None:
            continue
        if m[1] == "turn":
            turn = int(m[2])
            out[turn] = []
            continue
        out[turn].append(m)
    return out


class _Tracker:
    """What the log says each Pokémon has: HP, status, stat stages, item gone."""

    def __init__(self):
        self.hp: dict[tuple[int, int], tuple[int, int, str]] = {}
        self.boosts: dict[tuple[int, int], dict[str, int]] = {}
        self.no_item: set[tuple[int, int]] = set()
        self.active: dict[tuple[int, int], tuple[int, int]] = {}  # (side, slot) -> mon

    def see(self, m: list[str], index) -> None:
        kind = m[1]
        if len(m) < 3 or not m[2] or m[2][:2] not in ROLES:
            if kind in ("-clearallboost",):
                self.boosts.clear()
            return
        try:
            side, slot, name = _ident(m[2])
            mon = (side, index(side, name))
        except (ValueError, KeyError):
            return
        if kind in ("switch", "drag", "replace"):
            if slot is not None:
                old = self.active.get((side, slot))
                if old is not None:
                    self.boosts.pop(old, None)
                self.active[(side, slot)] = mon
            if len(m) > 4 and _hp(m[4]):
                self.hp[mon] = _hp(m[4])
        elif kind in ("-damage", "-heal", "-sethp") and len(m) > 3 and _hp(m[3]):
            self.hp[mon] = _hp(m[3])
        elif kind == "faint":
            self.hp[mon] = (0, 1, "fnt")
        elif kind == "-status" and len(m) > 3 and mon in self.hp:
            n, d, _ = self.hp[mon]
            self.hp[mon] = (n, d, m[3])
        elif kind == "-curestatus" and mon in self.hp:
            n, d, _ = self.hp[mon]
            self.hp[mon] = (n, d, "")
        elif kind in ("-boost", "-unboost") and len(m) > 4:
            b = self.boosts.setdefault(mon, {})
            v = int(m[4]) * (1 if kind == "-boost" else -1)
            b[m[3]] = max(-6, min(6, b.get(m[3], 0) + v))
        elif kind == "-setboost" and len(m) > 4:
            self.boosts.setdefault(mon, {})[m[3]] = int(m[4])
        elif kind in ("-clearboost",):
            self.boosts.pop(mon, None)
        elif kind == "-clearnegativeboost":
            b = self.boosts.get(mon, {})
            for k in list(b):
                b[k] = max(0, b[k])
        elif kind == "-enditem":
            self.no_item.add(mon)
        elif kind == "-item" and len(m) > 3 and not any("[identify]" in p for p in m[4:]):
            self.no_item.discard(mon)


def _choices_of_turn(events: list[list[str]], index) -> tuple[dict, dict, set]:
    """Per side: [slot a, slot b] chosen actions; per side the other switch-ins in
    order (after a move or a faint); the Pokémon that fainted."""
    chosen = {0: [None, None], 1: [None, None]}
    done = {0: [False, False], 1: [False, False]}
    mega = set()
    later: dict[int, list[tuple[int | None, int]]] = {0: [], 1: []}
    fainted = set()
    order: list[tuple[int, int]] = []  # the Pokémon that moved, in order
    script: dict[tuple[int, int], list[int]] = {}  # the HP each move hit left, in thousandths
    indirect: dict[tuple[int, int], list[int]] = {}  # the same for other damage
    misses: set = set()  # ((user side, user), (target side, target))
    upkeep = False
    any_move = False
    for n, m in enumerate(events):
        kind = m[1]
        if kind == "upkeep":
            upkeep = True
            continue
        if len(m) < 3 or not m[2] or m[2][:2] not in ROLES:
            continue
        try:
            side, slot, name = _ident(m[2])
            mon = index(side, name)
        except (ValueError, KeyError):
            continue
        if kind == "-damage" and len(m) > 3:
            hp = _hp(m[3])
            if hp is not None:  # what a move's hit (or recoil, Life Orb, ...) left the Pokémon at
                direct = not any(p.startswith("[from]") for p in m[4:])
                (script if direct else indirect).setdefault((side, mon), []).append(
                    0 if hp[0] == 0 else max(1, round(1000 * hp[0] / hp[1])))
        if kind == "-miss" and len(m) > 3 and m[3][:2] in ROLES:
            try:
                ts, _, tname = _ident(m[3])
                misses.add(((side, mon), (ts, index(ts, tname))))
            except (ValueError, KeyError):
                pass
        if kind == "-mega" and slot is not None:
            mega.add((side, slot))
        elif kind == "faint":
            fainted.add((side, mon))
        elif kind == "switch" and slot is not None and (upkeep or any_move or done[side][slot]):
            later[side].append((slot, mon))  # chosen switches go before every move: this one replaces
        elif kind in ("move", "switch", "cant") and slot is not None and not upkeep and not done[side][slot]:
            any_move |= kind == "move"
            done[side][slot] = True
            if kind == "move" and len(m) > 3 and not any(p.startswith("[from]") for p in m[4:]):
                target = m[4] if len(m) > 4 and m[4][:2] in ROLES else None
                if target is None:  # a line without its target ([still]): the next Pokémon the move touches
                    for e in events[n + 1:]:
                        if e[1] in ("move", "switch", "upkeep", "faint"):
                            break
                        if e[1] in ("-damage", "-miss", "-immune", "-activate", "-fail") and len(e) > 2 and e[2][:2] in ROLES \
                                and not any(p.startswith("[from]") for p in e[3:]):
                            target = e[2] if e[1] != "-miss" else (e[3] if len(e) > 3 and e[3][:2] in ROLES else None)
                            break
                chosen[side][slot] = ("move", to_id_str(m[3]), target, (side, slot) in mega)
                order.append((side, mon))
            elif kind == "switch":
                chosen[side][slot] = ("switch", mon)
    return chosen, later, fainted, order, (script, indirect, mega, misses)


class ViewRebuild:
    """Rebuilds the battle a live poke-env DoubleBattle shows.

    teams: the packed teams [p1, p2] (ours exactly; the opponent's open team
    sheet). agent/opponent: who plays the seats of the rebuilt battle."""

    def __init__(self, teams: list[str], agent, opponent, side: int, seed: int | None = None):
        self.teams = teams
        self.names = [_names(t) for t in teams]
        self.agent, self.opponent, self.side = agent, opponent, side
        self.rng = random.Random(seed)
        self.unfilled = 0  # slots that played a filler (the log does not say what they chose)

    def index(self, side: int, name: str) -> int:
        names = self.names[side]
        if name in names:
            return names.index(name)
        for i, n in enumerate(names):  # a forme in the log, the base species in the sheet
            if name.startswith(n) or n.startswith(name):
                return i
        raise KeyError(name)

    # -- building ---------------------------------------------------------
    def build(self, messages, brought_own: list[int] | None = None) -> _Match:
        turns = turns_of(messages)
        m = _Match(Game(self.agent, self.opponent), self.side, self.teams, self.rng.randrange(2**62), SimStats())
        self._preview(m, turns, brought_own)
        track = _Tracker()
        for ev in turns.get(0, []):
            track.see(ev, self.index)
        last = max(turns)
        for t in range(1, last):
            if m.b.over:
                break
            self._patch(m, track)
            self._turn(m, turns[t], t)
            for ev in turns[t]:
                track.see(ev, self.index)
        self._patch(m, track)
        m._requests()
        return m

    def _preview(self, m: _Match, turns, brought_own) -> None:
        seen = {0: [], 1: []}
        leads = {0: [None, None], 1: [None, None]}
        for t in sorted(turns):
            for ev in turns[t]:
                if ev[1] in ("switch", "drag", "replace") and len(ev) > 2:
                    try:
                        side, slot, name = _ident(ev[2])
                        i = self.index(side, name)
                    except (ValueError, KeyError):
                        continue
                    if t == 0 and slot is not None:
                        leads[side][slot] = i
                    if i not in seen[side]:
                        seen[side].append(i)
        for side in (0, 1):
            order = [i for i in leads[side] if i is not None]
            pool = brought_own if (side == self.side and brought_own) else seen[side]
            order += [i for i in pool if i not in order]
            rest = [i for i in range(len(self.names[side])) if i not in order]
            self.rng.shuffle(rest)
            order = (order + rest)[:4]
            m.b.submit(side, "team " + ", ".join(str(i + 1) for i in order))
        m.resolved = True
        m.advance()

    def _request(self, m: _Match, side: int) -> dict:
        return json.loads(m.b.request_json(side))

    def _switch_to(self, req: dict, side: int, want: int) -> list[str]:
        """The switch choice that brings in team member `want` (none if it cannot)."""
        for k, p in enumerate(req.get("side", {}).get("pokemon", [])):
            try:
                name = to_id_str(p["ident"].split(": ", 1)[1])
                if self.index(side, name) == want and not p.get("active"):
                    return [f"switch {k + 1}"]
            except (IndexError, KeyError):
                continue
        return []

    def _slot_options(self, req: dict, side: int, slot: int, action, mega: bool = False) -> list[str]:
        active = req.get("active") or []
        mons = req.get("side", {}).get("pokemon", [])
        if slot >= len(active) or slot >= len(mons) or mons[slot].get("condition", "").startswith("0"):
            return ["pass"]
        moves = [mv["id"] for mv in active[slot].get("moves", [])]
        out = []
        if action is not None and action[0] == "switch":
            out += self._switch_to(req, side, action[1])
        elif action is not None and action[0] == "move" and action[1] in moves:
            _, mid, target, mega = action
            extra = " mega" if mega else ""
            if target:
                ts, tslot, _ = _ident(target)
                if tslot is not None:
                    loc = (tslot + 1) if ts != side else -(tslot + 1)
                    out.append(f"move {mid} {loc}{extra}")
            out.append(f"move {mid}{extra}")
            out += [f"move {mid} {loc}{extra}" for loc in (1, 2, -1, -2)]
        filler = []
        for k in range(len(moves)):
            filler += [f"move {k + 1} 1", f"move {k + 1}", f"move {k + 1} 2"]
        if mega:  # it mega evolved, then did not move (the filler is skipped)
            filler = [f + " mega" for f in filler] + filler
        return out + filler + ["pass"]

    def _submit(self, m: _Match, side: int, per_slot: list[list[str]]) -> None:
        for combo in itertools.islice(itertools.product(*per_slot), 400):
            choice = ", ".join(combo)
            try:
                if m.b.submit(side, choice):
                    m.resolved = True
                return
            except ValueError:
                continue
        if m.b.submit(side, "default"):
            m.resolved = True

    def _turn(self, m: _Match, events, t: int) -> None:
        chosen, later, fainted, moved, (script, indirect, megas, misses) = _choices_of_turn(events, self.index)
        fate = [[2] * 6, [2] * 6]  # hits beyond the log's leave a Pokémon standing
        st = m.b.state()
        order = [[0] * 6, [0] * 6]
        for k, (side, mon) in enumerate(moved):
            order[side][mon] = k + 1
        skip = [[False] * 6, [False] * 6]
        for side in (0, 1):  # a slot that did not move (flinched, fainted first, ...)
            for slot, pos in enumerate(st.sides[side].active):
                if pos is not None and slot < 2 and chosen[side][slot] is None:
                    skip[side][st.sides[side].team[pos].id] = True
        m.b.set_fate(fate)
        m.b.set_fate_order(order, skip)
        for (side, mon), hits in script.items():
            m.b.set_fate_script(side, mon, hits[:8])
        for (side, mon), hits in indirect.items():
            m.b.set_fate_indirect(side, mon, hits[:8])
        miss = [[0] * 6, [0] * 6]
        for (us, u), (ts, t) in misses:
            if u < 6 and t < 6:
                miss[us][u] |= 1 << (ts * 6 + t)
        m.b.set_fate_miss(miss)
        try:
            for side in (0, 1):
                if m.b.request_kind(side) != "move":
                    continue
                req = self._request(m, side)
                per = []
                for slot in (0, 1):
                    if chosen[side][slot] is None:
                        self.unfilled += 1
                    per.append(self._slot_options(req, side, slot, chosen[side][slot], (side, slot) in megas))
                self._submit(m, side, per)
            for _ in range(8):  # switch-ins after a move (U-turn, Eject Button) or a faint
                m.advance()
                if m.b.over:
                    break
                asked = False
                for side in (0, 1):
                    if m.b.request_kind(side) != "force_switch":
                        continue
                    asked = True
                    req = self._request(m, side)
                    need = req.get("forceSwitch", [False, False])
                    per = []
                    for slot in (0, 1):
                        if slot < len(need) and need[slot]:
                            nxt = next((x for x in later[side] if x[0] == slot), None)
                            if nxt is not None:
                                later[side].remove(nxt)
                            opts = self._switch_to(req, side, nxt[1]) if nxt else []
                            opts += [f"switch {k + 1}" for k in range(len(req["side"]["pokemon"]))] + ["pass"]
                            per.append(opts)
                        else:
                            per.append(["pass"])
                    self._submit(m, side, per)
                if not asked:
                    break
            m.advance()
        finally:
            m.b.set_fate(None)

    # -- making it show what the view shows --------------------------------------
    def _patch(self, m: _Match, track: _Tracker) -> None:
        for side in (0, 1):
            for mon in m.b.state().sides[side].team:
                if mon.hp == 0:
                    continue
                key = (side, mon.id)
                kw = {}
                if key in track.hp:
                    n, d, st = track.hp[key]
                    if n > 0:
                        kw["hp"] = n if d != 100 else max(1, round(n / 100 * _max_hp(mon)))
                    kw["status"] = st if st in STATUSES else ""
                b = track.boosts.get(key)
                kw["boosts"] = [int((b or {}).get(k, 0)) for k in BOOSTS]
                if key in track.no_item:
                    kw["item"] = ""
                m.b.patch(side, mon.id, **kw)

    def sync_view(self, m: _Match, live) -> None:
        """Set the rebuilt battle (engine and both seats' poke-env battles) to the
        live view's HP, status, stages and items, for every Pokémon it shows."""
        side = self.side
        for s, mons in ((side, live.team), (1 - side, live.opponent_team)):
            for p in mons.values():
                try:
                    i = self.index(s, to_id_str(p.name if getattr(p, "name", None) else p.species))
                except KeyError:
                    try:
                        i = self.index(s, to_id_str(p.species))
                    except KeyError:
                        continue
                eng = next((x for x in m.b.state().sides[s].team if x.id == i), None)
                if eng is None or eng.hp == 0 or p.fainted:
                    continue
                maxhp = _max_hp(eng)
                hp = p.current_hp if s == side else round(p.current_hp_fraction * maxhp)
                status = p.status.name.lower() if p.status is not None else ""
                status = {"fnt": ""}.get(status, status)
                boosts = [int(p.boosts.get(k, 0)) for k in BOOSTS]
                kw = dict(hp=max(1, int(hp)), status=status if status in STATUSES else "", boosts=boosts)
                if p.item == "":
                    kw["item"] = ""
                m.b.patch(s, i, **kw)
                for f in m.feeders:  # both seats' views of it
                    if f is None:
                        continue
                    q = _same_mon(f.battle, ROLES[s], p)
                    if q is None:
                        continue
                    q._current_hp = max(1, int(hp)) if ROLES[s] == f.battle.player_role else max(1, round(100 * hp / maxhp))
                    q._max_hp = maxhp if ROLES[s] == f.battle.player_role else 100
                    q._status = p.status
                    q._boosts = dict(p.boosts)
        m._requests()


def _max_hp(mon) -> int:
    st = mon.stats
    for k in ("hp", "Hp", "HP"):
        if hasattr(st, k):
            return int(getattr(st, k))
    return int(st[0])


def _same_mon(battle, role: str, p):
    team = battle.team if role == battle.player_role else battle.opponent_team
    for q in team.values():
        if q.species == p.species or to_id_str(q.name or "") == to_id_str(p.name or ""):
            return q
    return None


def matches(rebuilt, live) -> bool:
    """The rebuilt seat's view against the live one: turn, who is active and
    fainted on both sides, rounded HP."""
    def view(b):
        def act(mons):
            return tuple((p.species, round(p.current_hp_fraction, 1)) if p is not None else None for p in mons)

        def fnt(team):
            return sorted(p.species for p in team.values() if p.fainted)

        return b.turn, act(b.active_pokemon), act(b.opponent_active_pokemon), fnt(b.team), fnt(b.opponent_team)

    return view(rebuilt) == view(live)
