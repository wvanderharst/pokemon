"""Team styles, for opponents that play one kind of team only (gimmick exploiters)."""

from __future__ import annotations

SETUP = {"Swords Dance", "Nasty Plot", "Calm Mind", "Dragon Dance", "Quiver Dance", "Iron Defense", "Bulk Up",
         "Belly Drum", "Shell Smash", "Shift Gear", "Coil", "Tail Glow", "Clangorous Soul", "Victory Dance"}
STALL = {"Leech Seed", "Toxic", "Will-O-Wisp", "Recover", "Roost", "Slack Off", "Soft-Boiled", "Moonlight",
         "Synthesis", "Strength Sap", "Wish", "Substitute", "Yawn", "Life Dew", "Morning Sun", "Milk Drink"}
SLEEP = {"Spore", "Sleep Powder", "Hypnosis", "Yawn", "Dark Void", "Lovely Kiss", "Sing"}

# style -> (moves, how many of the team's move slots must hold one)
STYLES: dict[str, tuple[set[str], int]] = {
    "trickroom": ({"Trick Room"}, 1),
    "perish": ({"Perish Song"}, 1),
    "setup": (SETUP, 1),
    "stall": (STALL, 3),
    "sleep": (SLEEP, 1),
    "redirect": ({"Follow Me", "Rage Powder"}, 1),
}


def moves(team: str) -> list[str]:
    """Every move slot of a packed team."""
    return [m.strip() for mon in team.split("]") for m in mon.split("|")[4].split(",")]


def style_teams(teams: list[str], style: str | None, least: int = 10) -> list[str] | None:
    """The teams of a style; None (no restriction) without one."""
    if not style:
        return None
    if style not in STYLES:
        raise ValueError(f"unknown team style {style!r} (known: {', '.join(STYLES)})")
    names, k = STYLES[style]
    got = [t for t in teams if sum(m in names for m in moves(t)) >= k]
    if len(got) < least:
        raise ValueError(f"only {len(got)} teams of style {style!r}")
    return got
