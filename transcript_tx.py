"""Turns Showdown battle logs (poke-env's _replay_data) into a readable transcript."""
import json, re, sys
from pathlib import Path

STAT = {"atk": "Attack", "def": "Defense", "spa": "Sp. Atk", "spd": "Sp. Def", "spe": "Speed",
        "accuracy": "accuracy", "evasion": "evasion"}
STATUS = {"brn": "burned", "par": "paralyzed", "psn": "poisoned", "tox": "badly poisoned",
          "slp": "put to sleep", "frz": "frozen"}
CANT = {"par": "is paralyzed and can't move", "slp": "is fast asleep", "frz": "is frozen solid",
        "flinch": "flinches", "recharge": "must recharge"}


def convert(game: dict, labels: dict[str, str]) -> list[str]:
    side = {}                      # p1/p2 -> label
    maxhp = {}                     # mon id -> max hp for exact values
    out, notes = [], {}
    preview = {"p1": [], "p2": []}
    started = False
    lead = {"p1": [], "p2": []}

    def mon(ref):                  # "p1a: Sneasler" -> "Bot's Sneasler"
        s, _, name = ref.partition(": ")
        return f"{side.get(s[:2], s[:2])}'s {name}"

    def pct(ref, hp):
        if hp.startswith("0"):
            return 0
        a, _, b = hp.split()[0].partition("/")
        a, b = int(a), int(b or 100)
        return round(100 * a / b)

    def src(rest):
        for r in rest:
            if r.startswith("[from]"):
                return r[6:].strip().replace("item: ", "").replace("ability: ", "").replace("move: ", "")
        return None

    for m in game["log"]:
        if not m or len(m) < 2:
            continue
        kind, args = m[1], m[2:]
        if kind == "player" and len(args) >= 2:
            side[args[0]] = labels[args[1]]
        elif kind == "poke":
            preview[args[0]].append(args[1].split(",")[0])
        elif kind in ("switch", "drag"):
            who, details, hp = args[0], args[1], args[2]
            name = details.split(",")[0]
            s = who[:2]
            if not started:
                lead[s].append(name)
                continue
            p = pct(who, hp)
            verb = "is dragged in" if kind == "drag" else "comes in"
            out.append(f"- {side[s]}'s {name} {verb} ({p}% HP).")
        elif kind == "turn":
            if not started:
                started = True
                pre, out = out, []
                out.append(f"**Team preview.** {side['p1']}: {', '.join(preview['p1'])}.  ")
                out.append(f"{side['p2']}: {', '.join(preview['p2'])}.")
                out.append("")
                out.append(f"**Leads.** {side['p1']}: {' + '.join(lead['p1'])}. "
                           f"{side['p2']}: {' + '.join(lead['p2'])}.")
                if pre:
                    out.append("")
                    out += pre
            out.append("")
            out.append(f"**Turn {args[0]}**")
            out.append("")
        elif kind == "move":
            user, move = args[0], args[1]
            target = args[2] if len(args) > 2 and args[2] else ""
            tags = args[3:]
            line = f"- {mon(user)} uses **{move}**"
            if any(t.startswith("[spread]") for t in tags):
                line += " (hits more than one)"
            elif target and target.split(": ")[0][:3] != user.split(": ")[0][:3] and ": " in target:
                line += f" on {mon(target)}"
            if "[miss]" in tags:
                line += ", but misses"
            if "[notarget]" in tags:
                line += ", but there is no target"
            out.append(line + ".")
        elif kind in ("-supereffective", "-resisted", "-crit"):
            notes.setdefault(args[0], []).append({"-supereffective": "super effective",
                "-resisted": "not very effective", "-crit": "critical hit"}[kind])
        elif kind == "-damage":
            who, hp, rest = args[0], args[1], args[2:]
            p = pct(who, hp)
            why = src(rest)
            extra = ", ".join(notes.pop(who, []) + ([f"from {why}"] if why else []))
            if p == 0:
                out.append(f"  - {mon(who)} is knocked out" + (f" ({extra})" if extra else "") + ".")
            else:
                out.append(f"  - {mon(who)} drops to {p}%" + (f" ({extra})" if extra else "") + ".")
        elif kind == "-heal":
            who, hp, rest = args[0], args[1], args[2:]
            why = src(rest)
            out.append(f"  - {mon(who)} heals to {pct(who, hp)}%" + (f" ({why})" if why else "") + ".")
        elif kind == "faint":
            pass  # the knock-out is already written at the damage line
        elif kind == "-mega":
            out.append(f"- {mon(args[0])} **Mega Evolves** ({args[2] if len(args) > 2 else ''}).")
        elif kind in ("-boost", "-unboost"):
            n = int(args[2]) if len(args) > 2 and args[2].lstrip("-").isdigit() else 1
            word = "rises" if kind == "-boost" else "falls"
            if n == 0:
                continue
            amount = {1: "", 2: " sharply", 3: " drastically"}.get(n, f" by {n}")
            why = src(args[3:])
            out.append(f"  - {mon(args[0])}'s {STAT.get(args[1], args[1])} {word}{amount}"
                       + (f" ({why})" if why else "") + ".")
        elif kind == "-status":
            why = src(args[2:])
            out.append(f"  - {mon(args[0])} is {STATUS.get(args[1], args[1])}" + (f" ({why})" if why else "") + ".")
        elif kind == "-curestatus":
            out.append(f"  - {mon(args[0])} " + ("thaws out." if args[1] == "frz" else "is cured."))
        elif kind == "cant":
            out.append(f"- {mon(args[0])} {CANT.get(args[1], 'cannot move (' + args[1] + ')')}.")
        elif kind == "-activate":
            what = args[1].replace("move: ", "").replace("ability: ", "").replace("item: ", "")
            if what in ("Protect", "Detect", "Wide Guard", "Quick Guard", "Spiky Shield", "King's Shield",
                        "Baneful Bunker", "Silk Trap", "Burning Bulwark"):
                out.append(f"  - {mon(args[0])} is protected by {what}.")
            else:
                out.append(f"  - {mon(args[0])}: {what}.")
        elif kind == "-immune":
            out.append(f"  - It doesn't affect {mon(args[0])}.")
        elif kind == "-miss":
            out.append(f"  - {mon(args[0])} misses.")
        elif kind == "-fail":
            out.append("  - But it fails.")
        elif kind == "-ability":
            why = src(args[2:])
            if why == "Trace":
                out.append(f"- {mon(args[0])} copies {args[1]} with Trace.")
            else:
                out.append(f"- {mon(args[0])}'s {args[1]} activates.")
        elif kind == "-item":
            out.append(f"  - {mon(args[0])} has {args[1]}.")
        elif kind == "-enditem":
            verb = "eats its" if "[eat]" in args else "uses up its" if len(args) > 2 else "loses its"
            out.append(f"  - {mon(args[0])} {verb} {args[1]}.")
        elif kind == "-weather":
            if "[upkeep]" in args:
                continue
            names = {"RainDance": "Rain", "SunnyDay": "Harsh sunlight", "Sandstorm": "A sandstorm",
                     "Snowscape": "Snow", "Snow": "Snow"}
            if args[0] == "none":
                out.append("- The weather clears.")
            else:
                why = src(args[1:])
                of = next((a[5:] for a in args if a.startswith("[of] ")), None)
                by = f" ({mon(of)}'s {why})" if why and of else ""
                out.append(f"- {names.get(args[0], args[0])} starts{by}.")
        elif kind in ("-fieldstart", "-fieldend"):
            what = args[0].replace("move: ", "")
            out.append(f"- {what} {'starts' if kind == '-fieldstart' else 'ends'}.")
        elif kind in ("-sidestart", "-sideend"):
            who = side.get(args[0][:2], args[0])
            what = args[1].replace("move: ", "")
            out.append(f"- {what} {'starts' if kind == '-sidestart' else 'ends'} on {who}'s side.")
        elif kind in ("-start", "-end"):
            what = args[1].replace("move: ", "").replace("ability: ", "")
            if what.startswith("typechange"):
                continue
            out.append(f"  - {mon(args[0])}: {what} {'starts' if kind == '-start' else 'ends'}.")
        elif kind == "win":
            out.append("")
            out.append(f"**Winner: {labels.get(args[0], args[0])}.**")
        elif kind == "tie":
            out.append("")
            out.append("**Tie.**")
    return [l for i, l in enumerate(out) if i == 0 or l != out[i - 1] or not l.strip()]


if __name__ == "__main__":
    pass
