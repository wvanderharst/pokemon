"""What a move does, spelled out for the network (encoder.move_extra); checkpoints saved
before it load with zero weights on it; team-preview usage of support Pokémon."""

import numpy as np
import torch
from poke_env.battle import Move

from vgcbot import encoder as enc
from vgcbot.belief import DMG_F, EST_F
from vgcbot.model import ModelConfig, build_model, upgrade_state_dict
from vgcbot.support import preview_table, preview_usage, support_table
from vgcbot.vocab import Vocab

BOOST = {k: i for i, k in enumerate(enc.BOOST_KEYS)}
N = len(enc.BOOST_KEYS)


def extra(move_id):
    return enc.move_extra(move_id, Move(move_id, gen=9).entry)


def block(f, name):
    """The slice of move_extra named `name`."""
    sizes = [("target", N), ("self", N), ("sec_target", N), ("sec_self", N),
             ("status", len(enc.MOVE_STATUSES)), ("volatile", len(enc.MOVE_VOLATILES)),
             ("weather", len(enc.MOVE_WEATHERS)), ("terrain", len(enc.MOVE_TERRAINS)),
             ("side", len(enc.MOVE_SIDES)), ("pseudo", len(enc.MOVE_PSEUDO)),
             ("flags", len(enc.MOVE_FLAGS)), ("groups", len(enc.MOVE_GROUPS)), ("numbers", 3)]
    at = 0
    for n, k in sizes:
        if n == name:
            return f[at:at + k]
        at += k
    raise KeyError(name)


def test_sizes():
    assert len(extra("tackle")) == enc.MOVE_EXTRA_F
    assert enc.MOVE_F == 67 + enc.MOVE_EXTRA_F


def test_parting_shot_and_follow_me():
    ps = extra("partingshot")
    t = block(ps, "target")
    assert t[BOOST["atk"]] == -0.5 and t[BOOST["spa"]] == -0.5  # in Showdown's code, not its data
    fm = extra("followme")
    assert block(fm, "volatile")[enc.MOVE_VOLATILES.index("followme")] == 1
    assert block(fm, "groups")[list(enc.MOVE_GROUPS).index("redirect")] == 1
    assert block(extra("ragepowder"), "groups")[list(enc.MOVE_GROUPS).index("redirect")] == 1
    assert block(extra("helpinghand"), "volatile")[enc.MOVE_VOLATILES.index("helpinghand")] == 1


def test_other_effects():
    assert block(extra("closecombat"), "self")[BOOST["def"]] == -0.5
    assert block(extra("snarl"), "sec_target")[BOOST["spa"]] == -0.5
    assert block(extra("icywind"), "sec_target")[BOOST["spe"]] == -0.5
    assert block(extra("rockslide"), "volatile")[enc.MOVE_VOLATILES.index("flinch")] == 0.2
    assert block(extra("fakeout"), "groups")[list(enc.MOVE_GROUPS).index("first_turn")] == 1
    assert block(extra("nuzzle"), "status")[enc.MOVE_STATUSES.index("par")] == 1
    assert block(extra("trickroom"), "pseudo")[0] == 1
    assert block(extra("tailwind"), "side")[0] == 1
    assert block(extra("perishsong"), "groups")[list(enc.MOVE_GROUPS).index("perish")] == 1
    assert block(extra("bellydrum"), "self")[BOOST["atk"]] == 1
    assert block(extra("recover"), "numbers")[0] == 0.5


def test_old_checkpoint_upgrade_changes_nothing():
    torch.manual_seed(0)
    cfg = ModelConfig.small()
    model = build_model(cfg).eval()
    old_move = 67
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    w = sd["move_net.0.weight"]
    cut = cfg.d_move + enc.MOVE_F
    sd["move_net.0.weight"] = torch.cat([w[:, : cut - enc.MOVE_EXTRA_F], w[:, cut:]], 1)  # as saved before move_extra
    new = upgrade_state_dict(sd, cfg, {"move_f": old_move, "mon_f": enc.MON_F, "dmg_f": DMG_F, "est_f": EST_F})
    model.load_state_dict(new)
    x = torch.randn(3, 12, 4, enc.MOVE_F + DMG_F)
    x0 = x.clone()
    x0[..., enc.MOVE_F - enc.MOVE_EXTRA_F : enc.MOVE_F] = 0
    mv = torch.zeros(3, 12, 4, dtype=torch.long)
    emb = model.move_emb(mv)
    a = model.move_net(torch.cat([emb, x], -1))
    b = model.move_net(torch.cat([emb, x0], -1))
    assert torch.equal(a, b)


def test_preview_usage():
    vocab = Vocab.load()
    table, _ = support_table(vocab)
    pt = preview_table(table, vocab)
    assert table[vocab.moves["protect"]] and not pt[vocab.moves["protect"]]
    assert pt[vocab.moves["followme"]]
    moves = np.zeros((2, 12, 4), np.int64)
    moves[:, 2, 0] = vocab.moves["followme"]
    moves[:, 4, 1] = vocab.moves["protect"]  # Protect alone does not make a support Pokémon
    prev = {"obs": {"moves": moves, "preview_mask": np.ones((2, 6), bool)},
            "picks": np.array([[0, 1, 3, 5], [2, 0, 1, 3]])}
    assert preview_usage(prev, pt) == (2, 1)
