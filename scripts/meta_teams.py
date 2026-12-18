"""Meta-like VGC teams from Smogon's usage statistics.

    curl -O https://www.smogon.com/stats/2026-11/chaos/gen9championsvgc2026regmc-1760.json
    python scripts/meta_teams.py gen9championsvgc2026regmc-1760.json 2000 data/teams_meta.packed

Each team starts from a Pokémon drawn by usage; each next member is drawn by how often
players pair it with the ones already chosen (the statistics' teammate counts). Each set
draws an item (Item Clause, at most two Mega Stones), ability and spread (nature and stat
points) by how often players use them, and keeps each move with the share of players who
run it, most used first; attacks that do not fit the spread (physical on a special
attacker, or the other way round) are 10x less likely. A Mega Pokémon gets its stone and
the form that Mega Evolves (Floette-Eternal for Mega Floette). Teams that Showdown's
validator rejects for the format are dropped. Needs Node.js and Showdown (setup.sh).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "scripts" / "team_tools.js"


def showdown(showdown_dir: str, *args: str, stdin: str | None = None) -> str:
    return subprocess.run(["node", str(TOOLS), showdown_dir, *args], input=stdin, capture_output=True,
                          text=True, check=True).stdout


sys.path.insert(0, str(ROOT))
from vgcbot.teams import ability_usage, fix_team  # noqa: E402

MAX_STONES = 2  # one Pokémon Mega Evolves per battle; real teams carry one or two stones


def weighted(rng: random.Random, items, k: int = 1, exclude=()) -> list:
    pool = [(x, w) for x, w in items if w > 0 and x not in exclude]
    out = []
    for _ in range(k):
        if not pool:
            break
        r = rng.random() * sum(w for _, w in pool)
        for i, (x, w) in enumerate(pool):
            r -= w
            if r <= 0:
                break
        out.append(pool.pop(i)[0])
    return out


def base_species(name: str) -> str:
    return re.sub(r"-Mega(-[XYZ])?$", "", name)


def species_clause_key(name: str) -> str:
    return base_species(name).split("-")[0]


class Generator:
    def __init__(self, stats: dict, stones: dict[str, str], move_cats: dict[str, str], min_usage: float = 0.004):
        self.data = stats["data"]
        self.stones, self.move_cats = stones, move_cats
        self.names = [n for n, v in self.data.items() if v["usage"] >= min_usage]

    def team(self, rng: random.Random) -> list[dict]:
        d = self.data
        team = weighted(rng, [(n, d[n]["usage"]) for n in self.names])
        while len(team) < 6:
            taken = {species_clause_key(t) for t in team}
            full = sum("-Mega" in t for t in team) >= MAX_STONES
            score = []
            for n in self.names:
                if n in team or species_clause_key(n) in taken or (full and "-Mega" in n):
                    continue
                together = sum(max(d[t]["Teammates"].get(n, 0.0), 0.0) / max(d[t]["Raw count"], 1) for t in team)
                score.append((n, together / len(team) + 0.02 * d[n]["usage"]))
            team += weighted(rng, score)
        sets, items_used, megas = [], set(), 0
        reserved = sum("-Mega" in n for n in team)  # Mega forms bring their own stone
        for n in team:
            v = d[n]
            items = sorted(v["Items"].items(), key=lambda x: -x[1])
            if "-Mega" in n:
                item = items[0][0]
                reserved -= 1
            else:
                banned = items_used | {"nothing", ""} | (set(self.stones) if megas + reserved >= MAX_STONES else set())
                item = (weighted(rng, items, exclude=banned) or [""])[0]
            if item in items_used:
                item = ""
            items_used.add(item)
            megas += item in self.stones
            ability = weighted(rng, v["Abilities"].items())[0]
            nature, points = weighted(rng, v["Spreads"].items())[0].split(":")
            points = points.split("/")
            sets.append(dict(species=self.stones.get(item, base_species(n)), item=item, ability=ability,
                             nature=nature, evs=points, moves=self.moves(rng, v, points)))
        return sets

    def moves(self, rng: random.Random, v: dict, points: list[str]) -> list[str]:
        atk, spa = int(points[1] or 0), int(points[3] or 0)
        side = "Special" if spa > atk + 8 else "Physical" if atk > spa + 8 else None
        total = max(sum(v["Abilities"].values()), 1e-9)

        def share(m, w):
            cat = self.move_cats.get(m)
            return w / total * (0.1 if side and cat in ("Physical", "Special") and cat != side else 1.0)

        ranked = sorted(((m, share(m, w)) for m, w in v["Moves"].items() if m), key=lambda x: -x[1])
        moves = [m for m, s in ranked if rng.random() < min(s, 1.0)][:4]
        return moves + weighted(rng, ranked, k=4 - len(moves), exclude=set(moves))


def packed(sets: list[dict]) -> str:
    return "]".join("|".join([s["species"], "", s["item"], s["ability"], ",".join(s["moves"]), s["nature"],
                              ",".join("" if e == "0" else e for e in s["evs"]), "", "", "", "50", ""])
                    for s in sets)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stats", help="Smogon chaos JSON")
    ap.add_argument("n", type=int, help="teams to write")
    ap.add_argument("out")
    ap.add_argument("--format", default="gen9championsvgc2026regmd", help="validate for this format")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--showdown-dir", default=str(ROOT / "pokemon-showdown"))
    args = ap.parse_args(argv)
    gen = Generator(json.load(open(args.stats)), json.loads(showdown(args.showdown_dir, "megastones")),
                    json.loads(showdown(args.showdown_dir, "movecats")))
    rng = random.Random(args.seed)
    usage = ability_usage()
    kept = []
    while len(kept) < args.n:
        # each Pokémon with one of its own abilities (usage lists a Mega's under the Mega)
        batch = [fix_team(packed(gen.team(rng)), usage) for _ in range(args.n - len(kept))]
        verdicts = showdown(args.showdown_dir, "validate", args.format, stdin="\n".join(batch) + "\n").splitlines()
        good = [t for t, v in zip(batch, verdicts) if v == "OK"]
        print(f"{len(good)} of {len(batch)} teams valid for {args.format}", file=sys.stderr)
        kept += good
    Path(args.out).write_text("\n".join(kept) + "\n")


if __name__ == "__main__":
    main()
