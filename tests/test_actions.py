import numpy as np
import torch

from vgcbot.actions import (
    GIMMICK_START,
    N_ACTIONS,
    PASS,
    decode_action,
    joint_mask_np,
    joint_mask_torch,
    move_action,
    move_logit_index,
)


def test_layout_matches_poke_env():
    # poke-env DoublesEnv: move = (a-7)%20//5, target = (a-7)%5-2, gimmick = (a-7)//20
    for a in range(7, N_ACTIONS):
        d = decode_action(a)
        assert d["move"] == (a - 7) % 20 // 5
        assert d["target"] == (a - 7) % 5 - 2
        assert d["gimmick"] == (a - 7) // 20
        assert move_action(d["move"], d["target"], d["gimmick"]) == a
    assert decode_action(0) == {"kind": "pass"}
    assert decode_action(3) == {"kind": "switch", "team_index": 2}


def test_move_logit_index_covers_all_moves_once():
    idx = move_logit_index().flatten().tolist()
    assert sorted(idx) == list(range(7, N_ACTIONS))


def test_joint_rules():
    m = np.zeros(N_ACTIONS, bool)
    m[[3, 4, move_action(0, 1, 0), move_action(0, 1, 1)]] = True
    after_switch = joint_mask_np(m, 3)
    assert not after_switch[3] and after_switch[4]
    after_mega = joint_mask_np(m, move_action(1, 2, 1))
    assert not after_mega[GIMMICK_START:].any() and after_mega[move_action(0, 1, 0)]
    only = np.zeros(N_ACTIONS, bool)
    only[5] = True
    assert joint_mask_np(only, 5)[PASS]
    # Both actives fainted, one replacement left: slot 2 cannot also pass.
    last = np.zeros(N_ACTIONS, bool)
    last[[PASS, 4]] = True
    after_pass = joint_mask_np(last, PASS)
    assert not after_pass[PASS] and after_pass[4]
    assert joint_mask_np(last, 4)[PASS] and not joint_mask_np(last, 4)[4]


def test_joint_mask_torch_matches_numpy():
    rng = np.random.default_rng(0)
    masks = rng.random((64, N_ACTIONS)) < 0.15
    a1 = rng.integers(0, N_ACTIONS, 64)
    got = joint_mask_torch(torch.from_numpy(masks), torch.from_numpy(a1)).numpy()
    want = np.stack([joint_mask_np(m, int(a)) for m, a in zip(masks, a1)])
    assert (got == want).all()
