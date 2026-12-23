import numpy as np
import pytest
import torch

from vgcbot.actions import N_ACTIONS, N_PICKS, joint_mask_torch
from vgcbot.belief import DMG_F, EST_F
from vgcbot.encoder import FIELD_F, MON_F, MOVE_F, N_OPP_CLASSES
from vgcbot.model import ModelConfig, add_smolgen, build_model, load_checkpoint, save_checkpoint
from vgcbot.policy import act, evaluate, kl_from_uniform, opp_loss, preview_act, preview_evaluate, to_torch


def fake_batch(B=8, seed=0):
    rng = np.random.default_rng(seed)
    present = np.ones((B, 12), bool)
    present[:, 10:] = False  # two opponent Pokémon not seen
    mask = rng.random((B, 2, N_ACTIONS)) < 0.2
    mask[:, :, 0] |= ~mask.any(-1)
    moves = rng.integers(2, 200, (B, 12, 4))
    moves[:, 1, 3] = 0  # slot 2's active knows three moves
    obs = {
        "species": rng.integers(2, 100, (B, 12)),
        "items": rng.integers(0, 50, (B, 12)),
        "abilities": rng.integers(0, 50, (B, 12)),
        "moves": moves,
        "mon_x": rng.random((B, 12, MON_F), dtype=np.float32),
        "move_x": rng.random((B, 12, 4, MOVE_F), dtype=np.float32),
        "field_x": rng.random((B, FIELD_F), dtype=np.float32),
        "est_x": rng.random((B, 12, EST_F), dtype=np.float32),
        "dmg_x": rng.random((B, 12, 4, DMG_F), dtype=np.float32),
        "present": present,
        "own_active_idx": np.tile([0, 1], (B, 1)),
        "target_idx": np.tile([1, 0, -1, 6, 7], (B, 1)),
        "mask": mask,
        "preview_mask": np.ones((B, 6), bool),
    }
    obs["own_active_idx"][0] = [0, -1]  # one battle with a single active Pokémon
    return to_torch(obs, "cpu")


def small_model():
    torch.manual_seed(0)
    return build_model(ModelConfig.small()).eval()


def test_act_respects_masks_and_logp_matches_evaluate():
    model = small_model()
    obs = fake_batch()
    a1, a2, logp, value = act(model, obs)
    assert obs["mask"][torch.arange(8), 0, a1].all()
    m2 = joint_mask_torch(obs["mask"][:, 1], a1)
    assert m2[torch.arange(8), a2].all()
    assert ((value >= 0) & (value <= 1)).all()  # a win probability
    with torch.no_grad():
        out = evaluate(model, obs, a1, a2)
    assert torch.allclose(logp, out.logp, atol=1e-5)
    assert torch.allclose(value, out.value, atol=1e-5)
    assert (out.entropy >= 0).all()
    assert (out.zero_avoid >= -1e-5).all()
    assert out.opp_logits.shape == (8, 2, N_OPP_CLASSES)
    # The opponent-action head never picks a move slot that is empty.
    assert out.opp_logits[:, 0, :4].isfinite().all()


def test_zero_avoid_is_zero_for_uniform_and_grows_when_peaked():
    mask = torch.tensor([[True, True, False, True]])
    flat = torch.zeros(1, 4).masked_fill(~mask, -1e9)
    peaked = torch.tensor([[8.0, 0.0, 0.0, 0.0]]).masked_fill(~mask, -1e9)
    assert kl_from_uniform(flat, mask).abs().item() < 1e-6
    assert kl_from_uniform(peaked, mask).item() > 1.0


def test_opp_loss_ignores_unknown_labels():
    logits = torch.zeros(3, 2, N_OPP_CLASSES)
    labels = torch.tensor([[0, -1], [-1, -1], [4, 2]])
    loss, hits, n = opp_loss(logits, labels)
    assert n == 3 and torch.isclose(loss, torch.log(torch.tensor(float(N_OPP_CLASSES))))
    loss, hits, n = opp_loss(logits, torch.full((3, 2), -1))
    assert n == 0 and loss.item() == 0.0


def test_preview_picks_four_distinct():
    model = small_model()
    obs = fake_batch()
    picks, logp, _ = preview_act(model, obs)
    assert picks.shape == (8, N_PICKS)
    for row in picks.tolist():
        assert len(set(row)) == N_PICKS and all(0 <= p < 6 for p in row)
    with torch.no_grad():
        out = preview_evaluate(model, obs, picks)
    assert torch.allclose(logp, out.logp, atol=1e-5)


def test_gradients_flow():
    model = small_model().train()
    obs = fake_batch()
    a1, a2, _, _ = act(model, obs)
    out = evaluate(model, obs, a1, a2)
    labels = torch.tensor([[0, 4]] * 8)
    loss = -out.logp.mean() + out.value_logit.pow(2).mean() + opp_loss(out.opp_logits, labels)[0] + out.zero_avoid.mean()
    loss.backward()
    # form_net only learns from stone holders, which fake_batch has none of (test_forms_mega_and_tera)
    grads = [p.grad for k, p in model.named_parameters() if p.requires_grad and not k.startswith("form_net")]
    assert sum(g is not None and g.abs().sum().item() > 0 for g in grads) > len(grads) * 0.8


def test_checkpoint_round_trip(tmp_path):
    model = small_model()
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, stage="test")
    loaded, meta = load_checkpoint(path)
    obs = fake_batch()
    a = act(model, obs, greedy=True)
    b = act(loaded.eval(), obs, greedy=True)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert meta["stage"] == "test"


def test_checkpoint_without_damage_features_plays_as_before(tmp_path):
    """A checkpoint saved before est_x / dmg_x loads with zero weights on them: it plays
    as it did, whatever those inputs hold."""
    from vgcbot.model import upgrade_state_dict

    model = small_model()
    cfg = model.cfg
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    w = sd["move_net.0.weight"]
    cut = cfg.d_move + MOVE_F
    sd["move_net.0.weight"] = torch.cat([w[:, :cut], w[:, cut + DMG_F :]], 1)
    w = sd["mon_net.0.weight"]
    cut = cfg.d_species + cfg.d_item + cfg.d_ability + MON_F
    sd["mon_net.0.weight"] = torch.cat([w[:, :cut], w[:, cut + EST_F :]], 1)
    model.load_state_dict(upgrade_state_dict(sd, cfg, {"move_f": MOVE_F, "mon_f": MON_F}))
    model.eval()
    obs = fake_batch()
    zero = dict(obs, est_x=torch.zeros_like(obs["est_x"]), dmg_x=torch.zeros_like(obs["dmg_x"]))
    with torch.no_grad():
        a, b = model.encode(obs)[0], model.encode(zero)[0]
    assert torch.allclose(a, b)


def test_checkpoint_before_last_move_and_status_turns_plays_as_before():
    """A checkpoint saved with 6 damage and 18 stat features (before the last-move flag
    and the sleep and toxic turns) loads with zero weights on the new ones."""
    from vgcbot.model import upgrade_state_dict

    model = small_model()
    cfg = model.cfg
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    w = sd["move_net.0.weight"]
    cut = cfg.d_move + MOVE_F + 6
    sd["move_net.0.weight"] = torch.cat([w[:, :cut], w[:, cut + DMG_F - 6 :]], 1)
    w = sd["mon_net.0.weight"]
    cut = cfg.d_species + cfg.d_item + cfg.d_ability + MON_F + 18
    sd["mon_net.0.weight"] = torch.cat([w[:, :cut], w[:, cut + EST_F - 18 :]], 1)
    feats = {"move_f": MOVE_F, "mon_f": MON_F, "dmg_f": 6, "est_f": 18}
    model.load_state_dict(upgrade_state_dict(sd, cfg, feats))
    model.eval()
    obs = fake_batch()
    est, dmg = obs["est_x"].clone(), obs["dmg_x"].clone()
    est[..., 18:] = 0
    dmg[..., 6:] = 0
    with torch.no_grad():
        a, b = model.encode(obs)[0], model.encode(dict(obs, est_x=est, dmg_x=dmg))[0]
    assert torch.allclose(a, b)


def test_old_checkpoints_are_refused(tmp_path):
    path = tmp_path / "old.pt"
    torch.save({"config": ModelConfig.small().to_dict(), "vocab_sizes": {}, "state_dict": {}}, path)
    with pytest.raises(ValueError, match="version 1"):
        load_checkpoint(path)


def test_half_export_plays_like_the_original(tmp_path):
    from vgcbot.export import export_half

    model = small_model()
    save_checkpoint(tmp_path / "full.pt", model, stage="test")
    export_half(str(tmp_path / "full.pt"), str(tmp_path / "half.pt"))
    small, _ = load_checkpoint(tmp_path / "half.pt")
    assert all(p.dtype == torch.float32 for p in small.parameters())
    assert (tmp_path / "half.pt").stat().st_size < 0.6 * (tmp_path / "full.pt").stat().st_size
    obs = fake_batch()
    with torch.no_grad():
        a, b = act(model, obs, greedy=True), act(small.eval(), obs, greedy=True)
    assert torch.equal(a[0], b[0]) and torch.allclose(a[3], b[3], atol=1e-3)


def test_forms_mega_and_tera():
    """A stone holder's token knows its Mega form until the side's Mega is used; Tera is read
    only when the observation has it; a run saved before all this continues the same."""
    from vgcbot.belief import MEGA_USED
    from vgcbot.model import upgrade_training
    from vgcbot.vocab import default_vocab

    v = default_vocab()
    torch.manual_seed(0)
    model = build_model(ModelConfig.small()).eval()
    obs = fake_batch()
    obs["field_x"][:, MEGA_USED : MEGA_USED + 2] = 0
    before = model.encode(obs)[0]
    assert not model.forms(obs).any()  # zero until trained
    torch.nn.init.ones_(model.form_net[2].weight)
    obs["items"][:] = 0
    obs["species"][:, 0], obs["items"][:, 0] = v.species_id("charizard"), v.item_id("charizarditey")
    obs["species"][:, 7], obs["items"][:, 7] = v.species_id("charizard"), v.item_id("charizarditex")
    f = model.forms(obs)
    assert f[:, 0].any() and f[:, 7].any() and not torch.allclose(f[:, 0], f[:, 7])
    assert not f[:, [1, 2, 3, 4, 5, 6, 8, 9, 10, 11]].any()
    obs["field_x"][:, MEGA_USED] = 1
    g = model.forms(obs)
    assert not g[:, 0].any() and torch.equal(g[:, 7], f[:, 7])
    tera = torch.zeros_like(obs["species"])
    tera[:, 3] = 5
    t = model.forms({**obs, "tera": tera})
    assert t[:, 3].any() and torch.equal(t[:, 7], g[:, 7]) and not t[:, 0].any()

    # a run saved with 7 damage inputs and no form_net
    model = build_model(ModelConfig.small())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.value(model.encode(fake_batch())[0]).sum().backward()
    opt.step()
    cut = model.cfg.d_move + MOVE_F + 7
    trim = lambda w: torch.cat([w[:, :cut], w[:, cut + DMG_F - 7 :]], 1)
    names = [k for k, _ in model.named_parameters()]
    sd = {k: trim(w) if k == "move_net.0.weight" else w for k, w in model.state_dict().items() if "form_net" not in k}
    old = opt.state_dict()
    i = names.index("move_net.0.weight")
    keep = [j for j, k in enumerate(names) if "form_net" not in k]
    state = {j: {k: trim(x) if j == i and k != "step" else x for k, x in old["state"][j].items()} for j in keep if j in old["state"]}
    saved = {"state": state, "param_groups": [{**old["param_groups"][0], "params": keep}]}
    fresh = build_model(ModelConfig.small())
    opt2 = torch.optim.AdamW(fresh.parameters(), lr=1e-3)
    w, m = upgrade_training(sd, saved, fresh)
    fresh.load_state_dict(w)
    opt2.load_state_dict(m)
    x = fake_batch()
    x["dmg_x"][..., 7:] = 0
    with torch.no_grad():
        assert torch.allclose(model.encode(x)[0], fresh.encode(x)[0], atol=1e-6)
        assert torch.allclose(fresh.encode({**x, "dmg_x": x["dmg_x"][..., :7]})[0], fresh.encode(x)[0])
    fresh.value(fresh.encode(x)[0]).sum().backward()
    opt2.step()


def test_smolgen_starts_as_the_same_network_and_learns(tmp_path):
    base = small_model()
    model = add_smolgen(base, 64).eval()
    assert model.cfg.smolgen == 64 and "smolgen" not in base.cfg.to_dict() and model.n_params() > base.n_params()
    obs = fake_batch()
    h0, _ = base.encode(obs)
    h1, _ = model.encode(obs)
    assert torch.allclose(h0, h1, atol=1e-5)
    # one step moves the shared matrix, the next also everything before it
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    for _ in range(2):
        opt.zero_grad()
        a1, a2, _, _ = act(model, obs)
        out = evaluate(model, obs, a1, a2)
        (out.value_logit.sum() - out.logp.sum()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    assert all(p.grad.abs().sum() > 0 for k, p in model.named_parameters() if k.startswith("smolgen"))
    # what an absent Pokémon's inputs hold still changes nothing, and it survives saving
    other = {**obs, "mon_x": obs["mon_x"].clone()}
    other["mon_x"][:, 10:] = 9.0
    h2, h3 = model.encode(obs)[0], model.encode(other)[0]
    seen = torch.ones(h2.shape[1], dtype=torch.bool)
    seen[4 + 10 : 4 + 12] = False
    assert torch.allclose(h2[:, seen], h3[:, seen], atol=1e-5)
    save_checkpoint(tmp_path / "m.pt", model)
    assert torch.equal(load_checkpoint(tmp_path / "m.pt")[0].eval().encode(obs)[0], h2)


def test_upgrade_training_with_smolgen_keeps_every_moment():
    """form_net stands between the old parameters and the smolgen module: each moment has to
    stay with its own parameter."""
    from vgcbot.model import ModelConfig, build_model, resume_smolgen, upgrade_training

    model = build_model(ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, smolgen=16))
    names = [k for k, _ in model.named_parameters()]
    old = [k for k in names if not k.startswith("form_net.")]
    params = dict(model.named_parameters())
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("form_net.")}
    saved = {"state": {i: {"step": torch.tensor(1.0), "exp_avg": torch.full_like(params[k], float(i)),
                           "exp_avg_sq": torch.full_like(params[k], float(i))} for i, k in enumerate(old)},
             "param_groups": [{"lr": 1e-4, "params": list(range(len(old)))}]}
    w, m = resume_smolgen(*upgrade_training(sd, saved, model), model)
    model.load_state_dict(w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    opt.load_state_dict({**opt.state_dict(), "state": m["state"], "param_groups": [{**opt.state_dict()["param_groups"][0], **m["param_groups"][0]}]})
    for i, k in enumerate(old):
        assert (opt.state[params[k]]["exp_avg"] == float(i)).all(), k
    assert not any(opt.state.get(params[k]) for k in names if k.startswith("form_net."))
