"""How often the bot picks support moves, and a zero-avoiding weight that follows it.

A *support move* is a status move (Protect, Tailwind, Trick Room, Follow Me, ...) or
Fake Out. For each training iteration, support_usage() counts, over the learner's own
decisions, the slots where an active Pokémon could use one of its support moves (a
chance) and the slots where it did (a use).

ZeroAvoid adapts the weight of the zero-avoiding term (KL from uniform, Jaxcalibur's
way of keeping rarely chosen actions alive) to that usage, conservatively: the
indicator is smoothed over iterations, the weight moves by at most a small factor per
iteration, stays within [low, high], and backs off faster than it rises when the
policy gets too random (turn entropy above a ceiling).

Team preview has its own weight, steered the same way by how often the bot brings a
*support Pokémon* (one with a support move other than a protection) when it has one:
preview_usage(). A bot that never brings its Indeedee never gets to try Follow Me.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .actions import MOVE_START, N_ACTIONS
from .vocab import Vocab

# Reported by name each iteration (others still count towards the indicator).
WATCH = ("fakeout", "protect", "tailwind", "trickroom", "followme", "ragepowder", "helpinghand",
         "partingshot", "wideguard", "perishsong")


def support_table(vocab: Vocab) -> tuple[np.ndarray, dict[int, str]]:
    """Boolean table over move ids: True for support moves; and id -> name for WATCH."""
    from poke_env.data import GenData

    dex = GenData.from_gen(9).moves
    table = np.zeros(max(vocab.moves.values()) + 1, bool)
    for name, i in vocab.moves.items():
        if name == "fakeout" or dex.get(name, {}).get("category") == "Status":
            table[i] = True
    names = {vocab.moves[n]: n for n in WATCH if n in vocab.moves}
    return table, names


def support_usage(turns: dict, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per move id, (chances, uses) over the decisions in a training batch of turns."""
    obs = turns["obs"]
    moves, idx, mask = obs["moves"], obs["own_active_idx"], obs["mask"]
    n = len(moves)
    rows = np.arange(n)
    chances = np.zeros(len(table), np.int64)
    uses = np.zeros(len(table), np.int64)
    for s, acts in ((0, turns["a1"]), (1, turns["a2"])):
        valid = idx[:, s] >= 0
        mv = moves[rows, np.where(valid, idx[:, s], 0)]                        # [n, 4] move ids
        legal = mask[:, s, MOVE_START:N_ACTIONS].reshape(n, 5, 4, 5).any(axis=(1, 3))  # [n, 4] per move slot
        chance = valid[:, None] & legal & table[np.clip(mv, 0, len(table) - 1)]
        np.add.at(chances, mv[chance], 1)
        a = np.asarray(acts)
        is_move = a >= MOVE_START
        slot = np.where(is_move, ((a - MOVE_START) % 20) // 5, 0)
        used = is_move & chance[rows, slot]
        np.add.at(uses, mv[rows, slot][used], 1)
    return chances, uses


def preview_table(table: np.ndarray, vocab: Vocab) -> np.ndarray:
    """support_table without the protections (Protect, Detect, ...): the moves that make a
    support Pokémon."""
    from poke_env.data import GenData

    dex = GenData.from_gen(9).moves
    out = table.copy()
    for name, i in vocab.moves.items():
        if dex.get(name, {}).get("stallingMove"):
            out[i] = False
    return out


def preview_usage(previews: dict, table: np.ndarray) -> tuple[int, int]:
    """Over the team previews of a training batch, (support Pokémon on the teams, support
    Pokémon brought). `table`: preview_table."""
    obs = previews["obs"]
    moves = np.clip(obs["moves"][:, :6], 0, len(table) - 1)        # [n, 6, 4] our six
    support = table[moves].any(axis=2) & obs["preview_mask"]       # [n, 6]
    picked = np.zeros_like(support)
    np.put_along_axis(picked, np.asarray(previews["picks"]), True, axis=1)
    return int(support.sum()), int((support & picked).sum())


def usage_rate(chances: np.ndarray, uses: np.ndarray, min_chances: int = 30) -> float | None:
    """Mean, over support moves with enough chances, of the share of chances used: each
    move counts once, so Protect (on most teams) does not drown out Trick Room."""
    ok = chances >= min_chances
    if not ok.any():
        return None
    return float((uses[ok] / chances[ok]).mean())


@dataclass
class ZeroAvoid:
    coef: float = 0.002
    low: float = 0.0005          # bounds on the weight
    high: float = 0.005          # 0.005 made the policy near uniform in an earlier run
    target_low: float = 0.05     # raise the weight while support usage is below this
    target_high: float = 0.15    # lower it while usage is above this
    step: float = 1.02           # at most x1.02 up per iteration ...
    back_off: float = 0.95       # ... and x0.95 down
    max_entropy: float = 1.1     # turn entropy above this: back off whatever the usage
    smooth: float = 0.8          # weight of the past in the smoothed usage
    usage: float | None = None   # smoothed usage

    def update(self, rate: float | None, entropy: float | None) -> float:
        """Folds in one iteration's usage and entropy; returns the weight for the next."""
        if rate is not None:
            self.usage = rate if self.usage is None else self.smooth * self.usage + (1 - self.smooth) * rate
        if entropy is not None and entropy > self.max_entropy:
            self.coef *= self.back_off
        elif self.usage is not None and self.usage < self.target_low:
            self.coef *= self.step
        elif self.usage is not None and self.usage > self.target_high:
            self.coef *= self.back_off
        self.coef = min(max(self.coef, self.low), self.high)
        return self.coef

    def state(self) -> dict:
        return asdict(self)
