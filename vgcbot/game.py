"""Which game the bot plays: Champions (the default) or Scarlet/Violet.

VGCBOT_GAME=sv switches the engine's rules, the move data and Terastallization, for
Regulations F and G. It is read from the environment so that worker processes follow.
"""

import os

GAME = os.environ.get("VGCBOT_GAME", "champions")
if GAME not in ("champions", "sv"):
    raise ValueError(f"VGCBOT_GAME is champions or sv, not {GAME!r}")
CHAMPIONS = GAME == "champions"
TERA = not CHAMPIONS
ENGINE_FORMAT = "championsvgc" if CHAMPIONS else "gen9vgc"  # pikapro's name for the rules
SHOWDOWN_FORMAT = "gen9championsvgc2026regmd" if CHAMPIONS else "gen9vgc2024regg"
