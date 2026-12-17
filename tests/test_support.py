"""Support-move counting and the adaptive zero-avoiding weight (vgcbot/support.py)."""
import numpy as np

from vgcbot.actions import N_ACTIONS, move_action
from vgcbot.support import ZeroAvoid, support_table, support_usage, usage_rate
from vgcbot.vocab import Vocab


def test_support_table_marks_status_moves_and_fake_out():
    v = Vocab.load()
    table, watch = support_table(v)
    for m in ("protect", "fakeout", "trickroom", "tailwind", "followme", "perishsong"):
        assert table[v.move_id(m)], m
    for m in ("earthquake", "flareblitz", "icywind"):
        assert not table[v.move_id(m)], m
    assert watch[v.move_id("fakeout")] == "fakeout"


def test_support_usage_counts_chances_and_uses():
    v = Vocab.load()
    table, _ = support_table(v)
    fake, prot, eq, rs = (v.move_id(m) for m in ("fakeout", "protect", "earthquake", "rockslide"))
    n = 3
    moves = np.zeros((n, 12, 4), np.int64)
    moves[:, 0] = [fake, prot, eq, rs]       # slot 1's Pokémon (token 0)
    moves[:, 1] = [eq, rs, eq, rs]           # slot 2's Pokémon (token 1): no support moves
    idx = np.array([[0, 1]] * n)
    mask = np.zeros((n, 2, N_ACTIONS), bool)
    mask[:, :, move_action(0, 1)] = mask[:, :, move_action(1, 0)] = mask[:, :, move_action(2, 0)] = True
    mask[2, 0, move_action(0, 1)] = False    # Fake Out not allowed in the third decision
    a1 = np.array([move_action(0, 1), move_action(2, 0), move_action(1, 0)])  # Fake Out, Earthquake, Protect
    a2 = np.array([move_action(2, 0)] * n)
    turns = {"obs": {"moves": moves, "own_active_idx": idx, "mask": mask}, "a1": a1, "a2": a2}
    chances, uses = support_usage(turns, table)
    assert (chances[fake], uses[fake]) == (2, 1)
    assert (chances[prot], uses[prot]) == (3, 1)
    assert chances[eq] == 0 and uses.sum() == 2
    assert usage_rate(chances, uses, min_chances=1) == (1 / 2 + 1 / 3) / 2
    assert usage_rate(chances, uses, min_chances=30) is None


def test_zero_avoid_moves_slowly_within_bounds():
    za = ZeroAvoid(coef=0.002)
    for _ in range(10):
        za.update(0.01, 0.8)                 # usage far below 5%: up by 2% an iteration
    assert abs(za.coef - 0.002 * 1.02 ** 10) < 1e-12
    for _ in range(200):
        za.update(0.0, 0.8)
    assert za.coef == 0.005                  # never above the ceiling
    za.update(0.0, 1.3)                      # too random: back off even though usage is low
    assert abs(za.coef - 0.005 * 0.95) < 1e-12
    for _ in range(200):
        za.update(0.5, 0.8)                  # usage well above 15%: down to the floor
    assert za.coef == 0.0005
    assert ZeroAvoid(**za.state()) == za     # survives a resume
