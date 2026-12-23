"""What the bot considered in a turn, in words for the battle chat (vgcbot.play --search).

Posted once the turn has been played (NeuralPlayer._comment), so it gives nothing away.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import belief as B
from . import damage as D
from .actions import decode_action

SLOT, REVEALED = 3, 7  # encoder._mon_features: active in slot 0, slot 1; seen in battle
LIMIT = 290  # the server cuts a message at 300


def _species(obs: dict, k: int) -> str:
    sp = B.species_name(int(obs["species"][k]))
    return D.species_entry(sp).get("name", sp) if sp else "?"


def _active(obs: dict, foe: bool, slot: int) -> str:
    if not foe:
        k = int(obs["own_active_idx"][slot])
        return _species(obs, k) if k >= 0 else "?"
    k = [k for k in range(6, 12) if obs["present"][k] and obs["mon_x"][k, SLOT + slot] > 0.5]
    return _species(obs, k[0]) if k else "an empty slot"


def action(obs: dict, a: int, slot: int, hide: bool = True) -> str | None:
    """One Pokémon's action; hide: do not name a switch-in the opponent has not seen."""
    d = decode_action(int(a))
    if d["kind"] == "pass":
        return None
    who = _active(obs, False, slot)
    if d["kind"] == "switch":
        k = d["team_index"]
        to = _species(obs, k) if not hide or obs["mon_x"][k, REVEALED] > 0.5 else "a Pokémon in the back"
        return f"{who} switches to {to}"
    mv = B.move_name(int(obs["moves"][int(obs["own_active_idx"][slot]), d["move"]]))
    out = f"{who} {D.move_entry(mv).get('name', mv) if mv else '?'}"
    if d["gimmick"]:
        out += {1: " (Mega)", 4: " (Tera)"}.get(d["gimmick"], "")
    t = d["target"]
    if t > 0:
        out += f" on {_active(obs, True, t - 1)}"
    elif t < 0 and -t - 1 != slot:
        out += f" on its partner {_active(obs, False, -t - 1)}"
    return out


def pair(obs: dict, c, hide: bool = True) -> str:
    return " + ".join(x for x in (action(obs, a, s, hide) for s, a in enumerate(c)) if x) or "nothing"


@lru_cache(maxsize=1024)
def _pct(p: float) -> str:
    return "<1%" if p < 0.005 else f"{round(100 * p)}%"


def _line(head: str, items: list[tuple[str, float]]) -> str:
    out = head
    for i, (text, p) in enumerate(items):
        more = f"{' ' if i == 0 else '; '}{i + 1}) {_pct(p)} {text}"
        if len(out) + len(more) > LIMIT:
            break
        out += more
    return out


def lineup(obs: dict, picks: list[int]) -> str:
    n = [_species(obs, k) for k in picks]
    return f"{n[0]} + {n[1]} (back: {n[2]}, {n[3]})"


def preview_lines(node, best: int, top: int = 3) -> list[str]:
    """The same for team preview (preview_search.PreviewNode). Our own back Pokémon are left
    out: they are still hidden after the first turn."""
    leads = lambda picks: " + ".join(_species(node.obs, k) for k in picks[:2])  # noqa: E731
    order = np.argsort([-s for s in node.scores], kind="stable")
    seen, after = set(), []
    for i in order:
        if frozenset(node.cands[i][:2]) not in seen:
            seen.add(frozenset(node.cands[i][:2]))
            after.append((leads(node.cands[i]), node.scores[i]))
    before: dict = {}
    for c, p in zip(node.cands, node.prior):
        k = frozenset(c[:2])
        before[k] = (leads(c), before.get(k, ("", 0.0))[1] + float(p))
    return [f"Team preview, I led with: {leads(node.cands[best])}"[:LIMIT],
            _line("Leads before search (how likely):", sorted(before.values(), key=lambda x: -x[1])[:top]),
            _line("Leads after search (my score):", after[:top]),
            _line("I expected you to bring:", [(lineup(node.opp_obs, c), p) for c, p in node.opp][:top])]


def lines(turn: int, node, best: int, top: int = 3) -> list[str]:
    """The chat lines for a searched decision (counted._Node, the candidate played)."""
    obs, names = node.obs, [pair(node.obs, c) for c in node.cands]
    if getattr(node, "secure", False):
        mix = sorted(((names[i], float(w)) for i, w in enumerate(node.mix) if w > 0), key=lambda x: -x[1])
        return [f"Turn {turn}, I played: {names[best]}"[:LIMIT],
                _line("Before search (how likely):", [(names[i], float(node.prior[i])) for i in range(len(names))][:top]),
                _line("I drew from:", mix[: top + 1]),
                _line("The answers I had to fear:", [(pair(node.opp_obs, c, hide=False), p) for c, p in node.opp][:top]),
                f"If you knew that and answered best, I would win {_pct(node.value)}."]
    before = [(names[i], float(node.prior[i])) for i in range(len(names))][:top]
    order = np.argsort([-s for s in node.scores], kind="stable")[:top]
    theirs = [(pair(node.opp_obs, c, hide=False), p) for c, p in node.opp][:top]
    return [f"Turn {turn}, I played: {names[best]}"[:LIMIT],
            _line("Before search (how likely):", before),
            _line("After search (my score):", [(names[i], node.scores[i]) for i in order]),
            _line("I expected you to:", theirs)] + _danger(node, best, names)


def _danger(node, best: int, names: list[str]) -> list[str]:
    """What could punish our move (vgcbot.punish), and the move we left for that reason."""
    if getattr(node, "danger", None) is None:
        return []
    say = lambda d: f"{pair(node.opp_obs, d[0], hide=False)} (costs me about {_pct(d[1])})"  # noqa: E731
    out = [f"A surprise that would punish me: {say(node.danger[best])}" if node.danger[best]
           else "I found no surprise that would punish my move."]
    if best != 0 and node.danger[0]:
        out.append(f"I liked {names[0]}, but it is punished by {say(node.danger[0])}")
    return [x[:LIMIT] for x in out]
