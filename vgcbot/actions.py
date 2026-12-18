"""The action space: 107 actions per active slot, as in poke-env's DoublesEnv.

    0                  pass (nothing to do in this slot)
    1..6               switch to the i-th Pokémon of battle.team
    7 + 20*g + 5*m + t move m (0..3) at target t (0..4 = Showdown target -2..2)
                       with gimmick g: 0 none, 1 Mega, 2 Z, 3 Dynamax, 4 Tera

Champions VGC only has Mega Evolution, so g is 0 or 1 in practice; keeping
poke-env's layout lets us reuse its legality masks and order conversion.

The two slots choose at once: the network scores every legal pair of actions
(pair_mask) and one pair is drawn from a single softmax over them. The joint
rules remove what Showdown would refuse: both slots switching to the same
Pokémon, both using the gimmick, or both passing when a replacement has to come
in (both actives fainted, one Pokémon left).
"""

from __future__ import annotations

import numpy as np
import torch

N_ACTIONS = 107
PASS = 0
SWITCH_START, SWITCH_END = 1, 7  # 1..6
MOVE_START = 7
GIMMICK_START = 27  # first action that uses a gimmick
N_MOVES, N_TARGETS, N_GIMMICKS = 4, 5, 5

# Team preview: pick 4 of 6 in order; the first two lead.
N_PICKS = 4
N_TEAM = 6


def move_action(move: int, target: int, gimmick: int = 0) -> int:
    """Action index for move slot `move`, Showdown target `target` (-2..2)."""
    return MOVE_START + 20 * gimmick + 5 * move + (target + 2)


def decode_action(a: int) -> dict:
    if a == PASS:
        return {"kind": "pass"}
    if SWITCH_START <= a < SWITCH_END:
        return {"kind": "switch", "team_index": a - 1}
    r = a - MOVE_START
    return {"kind": "move", "gimmick": r // 20, "move": (r % 20) // 5, "target": r % 5 - 2}


def move_logit_index() -> torch.Tensor:
    """[4 moves, 5 gimmicks, 5 targets] -> action index, for scattering head output."""
    idx = torch.empty(N_MOVES, N_GIMMICKS, N_TARGETS, dtype=torch.long)
    for m in range(N_MOVES):
        for g in range(N_GIMMICKS):
            for t in range(N_TARGETS):
                idx[m, g, t] = MOVE_START + 20 * g + 5 * m + t
    return idx


def joint_mask_np(mask2: np.ndarray, a1: int) -> np.ndarray:
    """Slot 2's legal actions once slot 1 has chosen a1."""
    m = mask2.copy()
    if SWITCH_START <= a1 < SWITCH_END:
        m[a1] = False
    if a1 >= GIMMICK_START:
        m[GIMMICK_START:] = False
    if a1 == PASS and m[SWITCH_START:SWITCH_END].any():
        m[PASS] = False
    if not m.any():
        m[PASS] = True
    return m


def pair_mask(mask1: torch.Tensor, mask2: torch.Tensor) -> torch.Tensor:
    """[B, 107, 107]: legal (slot 1, slot 2) pairs, from the slots' masks [B, 107].
    Row a1 is joint_mask_np(mask2, a1) where slot 1 may play a1, empty elsewhere.
    Elementwise only."""
    n = mask1.shape[1]
    dev = mask1.device
    rows = torch.arange(n, device=dev)[None, :, None]
    cols = torch.arange(n, device=dev)[None, None, :]
    m = mask2[:, None, :].expand(-1, n, -1)
    row_switch = (rows >= SWITCH_START) & (rows < SWITCH_END)
    m = m & ~(row_switch & (cols == rows))
    m = m & ~((rows >= GIMMICK_START) & (cols >= GIMMICK_START))
    # after rule one, a pass row still sees all of slot 2's switches (a pass is no switch)
    any_switch = mask2[:, SWITCH_START:SWITCH_END].any(dim=1)[:, None, None]
    m = m & ~((rows == PASS) & (cols == PASS) & any_switch)
    empty = ~m.any(dim=2, keepdim=True)
    m = m | (empty & (cols == PASS))
    return m & mask1[:, :, None]


def joint_mask_torch(mask2: torch.Tensor, a1: torch.Tensor) -> torch.Tensor:
    """Batched joint_mask_np: mask2 [B, 107] bool, a1 [B] long.

    Elementwise only (no boolean indexing), so on a GPU it never waits for the
    host."""
    cols = torch.arange(mask2.shape[1], device=mask2.device)[None, :]
    a1 = a1[:, None]
    is_switch = (a1 >= SWITCH_START) & (a1 < SWITCH_END)
    m = mask2 & ~(is_switch & (cols == a1))  # not the same Pokémon as slot 1
    m = m & ~((a1 >= GIMMICK_START) & (cols >= GIMMICK_START))  # one gimmick per turn
    must_switch = (a1 == PASS) & m[:, SWITCH_START:SWITCH_END].any(dim=1, keepdim=True)
    m = m & ~(must_switch & (cols == PASS))
    empty = ~m.any(dim=1, keepdim=True)
    return m | (empty & (cols == PASS))
