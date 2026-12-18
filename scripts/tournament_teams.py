"""Teams that placed well in real tournaments, from Limitless (play.limitlesstcg.com).

    python scripts/tournament_teams.py gen9championsvgc2026regmc-1760.json data/teams_tournament.packed \\
        --since 2026-09-01 --cache runs/limitless

Since 2026-09-01 covers Reg M-C (September to November) and Reg M-D (from December);
M-C teams that are not legal in M-D are dropped by the validator.

Limitless runs most online VGC tournaments and publishes every player's team list
(Pokémon, item, ability, moves, nature) with the standings. This takes the VGC
tournaments since --since with at least --min-players players, skips side formats
by name (off-meta, banlists, ...), and keeps the teams of the top --top share of
each (at least the top 4): the teams that got far.

The lists give no stat points, so each set gets the most used spread with its
nature for that Pokémon in Smogon's usage statistics (the stats file), or, when
there is none, 32 points in the stats the nature raises and in Speed (HP if the
nature lowers Speed), 2 in HP. A Mega Stone's holder becomes the form that Mega
Evolves (Floette-Eternal). Exact duplicates are dropped, and teams that
Showdown's validator rejects for the format. The players' names are not kept:
data/teams_tournament.json lists each team's tournament, date and placing.
Needs Node.js and Showdown (setup.sh).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meta_teams import ROOT, packed, showdown, species_clause_key  # noqa: E402
from vgcbot.teams import ability_usage, fix_team  # noqa: E402

API = "https://play.limitlesstcg.com/api"
SKIP = re.compile(r"off.?meta|ban.?list|underdog|little cup|\blc\b|mono.?type|draft|random|\bnfe\b|1v1|singles|"
                  r"\bbss\b|national dex|natdex|restricted|custom rules|no megas?|pick.?ban", re.I)
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
NATURES = {  # raised, lowered
    "Lonely": ("atk", "def"), "Brave": ("atk", "spe"), "Adamant": ("atk", "spa"), "Naughty": ("atk", "spd"),
    "Bold": ("def", "atk"), "Relaxed": ("def", "spe"), "Impish": ("def", "spa"), "Lax": ("def", "spd"),
    "Timid": ("spe", "atk"), "Hasty": ("spe", "def"), "Jolly": ("spe", "spa"), "Naive": ("spe", "spd"),
    "Modest": ("spa", "atk"), "Mild": ("spa", "def"), "Quiet": ("spa", "spe"), "Rash": ("spa", "spd"),
    "Calm": ("spd", "atk"), "Gentle": ("spd", "def"), "Sassy": ("spd", "spe"), "Careful": ("spd", "spa"),
}


def get(url: str, cache: Path | None):
    path = None
    if cache is not None:
        path = cache / (re.sub(r"[^A-Za-z0-9]+", "_", url[len(API):]).strip("_") + ".json")
        if path.exists():
            return json.loads(path.read_text())
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "vgcbot-team-import"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read())
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    time.sleep(0.3)  # be gentle with the API
    return data


def tournaments(since: str, min_players: int, cache: Path | None, max_pages: int = 200) -> list[dict]:
    """VGC tournaments from today back to `since` (newest first), big enough, not side formats.
    The list itself is never cached: it grows."""
    out = []
    for page in range(1, max_pages + 1):
        rows = get(f"{API}/tournaments?game=VGC&limit=50&page={page}", None)
        if not rows:
            break
        for t in rows:
            if t["date"][:10] >= since and t.get("players", 0) >= min_players and not SKIP.search(t["name"]):
                out.append(t)
        if rows[-1]["date"][:10] < since:
            break
    return out


def default_points(nature: str) -> list[int]:
    up, down = NATURES.get(nature, (None, None))
    points = dict.fromkeys(STATS, 0)
    if up:
        points[up] = 32
    points["spe" if down != "spe" and up != "spe" else "hp"] = 32
    left = 66 - sum(points.values())
    for s in ("hp", "def", "spd"):
        if left <= 0:
            break
        add = min(32 - points[s], left)
        points[s] += add
        left -= add
    return [points[s] for s in STATS]


def spread(stats: dict, species: str, nature: str) -> list[int]:
    """The most used stat points with this nature for this Pokémon (Smogon), else default_points."""
    v = stats.get(species) or stats.get(species.split("-")[0]) or {}
    best = max(((k, w) for k, w in v.get("Spreads", {}).items() if k.split(":")[0] == nature),
               key=lambda x: x[1], default=None)
    if best is None:
        return default_points(nature)
    return [int(x) for x in best[0].split(":")[1].split("/")]


def convert(deck: list[dict], canon: dict, stones: dict, stats: dict) -> list[dict] | None:
    sets = []
    for m in deck:
        species = canon["species"].get(m.get("id", ""), "") or canon["species"].get(m.get("name", ""), "")
        item = canon["items"].get(m.get("item") or "", "")
        ability = canon["abilities"].get(m.get("ability") or "", "")
        moves = [canon["moves"].get(a, "") for a in m.get("attacks") or []]
        nature = canon["natures"].get(m.get("nature") or "", "") or "Serious"
        if not species or not ability or not moves or not all(moves):
            return None
        stone = stones.get(re.sub(r"[^a-z0-9]", "", item.lower()))
        if stone and species_clause_key(stone) == species_clause_key(species):
            species = stone  # the form that Mega Evolves
        sets.append(dict(species=species, item=item, ability=ability, moves=moves[:4], nature=nature,
                         evs=[str(x) for x in spread(stats, species, nature)]))
    return sets if len(sets) == 6 else None


def signature(sets: list[dict]) -> tuple:
    return tuple(sorted((s["species"], s["item"], s["ability"], tuple(sorted(s["moves"]))) for s in sets))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stats", help="Smogon chaos JSON, for the stat points")
    ap.add_argument("out", help="packed teams, one per line (and OUT with .json: where each comes from)")
    ap.add_argument("--since", default="2026-09-01", help="first tournament date (YYYY-MM-DD)")
    ap.add_argument("--min-players", type=int, default=16)
    ap.add_argument("--top", type=float, default=0.125, help="share of each tournament's players to keep (at least 4)")
    ap.add_argument("--format", default="gen9championsvgc2026regmd", help="validate for this format")
    ap.add_argument("--cache", default=None, help="keep the downloaded standings here")
    ap.add_argument("--showdown-dir", default=str(ROOT / "pokemon-showdown"))
    args = ap.parse_args(argv)

    cache = Path(args.cache) if args.cache else None
    stats = json.load(open(args.stats))["data"]
    stones = json.loads(showdown(args.showdown_dir, "megastones"))
    tours = tournaments(args.since, args.min_players, cache)
    print(f"{len(tours)} tournaments since {args.since} with {args.min_players}+ players", file=sys.stderr)
    entries = []  # (tournament, placing, deck)
    for t in tours:
        rows = get(f"{API}/tournaments/{t['id']}/standings", cache)
        cut = max(4, round(t["players"] * args.top))
        for r in rows:
            if r.get("placing") and r["placing"] <= cut and r.get("decklist"):
                entries.append((t, r["placing"], r["decklist"]))
    req = {"species": set(), "items": set(), "abilities": set(), "moves": set(), "natures": set()}
    for _, _, deck in entries:
        for m in deck:
            req["species"].update(x for x in (m.get("id"), m.get("name")) if x)
            req["items"].add(m.get("item") or "")
            req["abilities"].add(m.get("ability") or "")
            req["moves"].update(m.get("attacks") or [])
            req["natures"].add(m.get("nature") or "")
    canon = json.loads(showdown(args.showdown_dir, "canon", stdin=json.dumps({k: sorted(v) for k, v in req.items()})))
    usage = ability_usage()
    teams, meta, seen, bad = [], [], set(), 0
    for t, placing, deck in entries:
        sets = convert(deck, canon, stones, stats)
        if sets is None:
            bad += 1
            continue
        sig = signature(sets)
        if sig in seen:
            continue
        seen.add(sig)
        teams.append(fix_team(packed(sets), usage))  # one of its own abilities each
        meta.append({"tournament": t["name"], "id": t["id"], "date": t["date"][:10], "players": t["players"],
                     "placing": placing})
    verdicts = showdown(args.showdown_dir, "validate", args.format, stdin="\n".join(teams) + "\n").splitlines()
    keep = [i for i, v in enumerate(verdicts) if v == "OK"]
    print(f"{len(entries)} top-placing team lists, {bad} incomplete, {len(teams)} distinct, "
          f"{len(keep)} valid for {args.format}", file=sys.stderr)
    out = Path(args.out)
    out.write_text("".join(teams[i] + "\n" for i in keep))
    out.with_suffix(".json").write_text(json.dumps([meta[i] for i in keep], indent=0, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
