import numpy as np
import torch

from vgcbot.actions import N_ACTIONS, N_PICKS, joint_mask_torch
from vgcbot.encoder import FIELD_F, MON_F, MOVE_F
from vgcbot.model import ModelConfig, build_model, load_checkpoint, save_checkpoint
from vgcbot.policy import act, evaluate, preview_act, preview_evaluate, to_torch


def fake_batch(B=8, seed=0):
    rng = np.random.default_rng(seed)
    present = np.ones((B, 12), bool)
    present[:, 10:] = False  # two opponent Pokémon not seen
    mask = rng.random((B, 2, N_ACTIONS)) < 0.2
    mask[:, :, 0] |= ~mask.any(-1)
    obs = {
        "species": rng.integers(2, 100, (B, 12)),
        "items": rng.integers(0, 50, (B, 12)),
        "abilities": rng.integers(0, 50, (B, 12)),
        "moves": rng.integers(0, 200, (B, 12, 4)),
        "mon_x": rng.random((B, 12, MON_F), dtype=np.float32),
        "move_x": rng.random((B, 12, 4, MOVE_F), dtype=np.float32),
        "field_x": rng.random((B, FIELD_F), dtype=np.float32),
        "present": present,
        "own_active_idx": np.tile([0, 1], (B, 1)),
        "target_idx": np.tile([1, 0, -1, 6, 7], (B, 1)),
        "mask": mask,
        "preview_mask": np.ones((B, 6), bool),
    }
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
    assert value.abs().le(1).all()
    with torch.no_grad():
        logp2, ent, value2, _ = evaluate(model, obs, a1, a2)
    assert torch.allclose(logp, logp2, atol=1e-5)
    assert torch.allclose(value, value2, atol=1e-5)
    assert (ent >= 0).all()


def test_preview_picks_four_distinct():
    model = small_model()
    obs = fake_batch()
    picks, logp, _ = preview_act(model, obs)
    assert picks.shape == (8, N_PICKS)
    for row in picks.tolist():
        assert len(set(row)) == N_PICKS and all(0 <= p < 6 for p in row)
    with torch.no_grad():
        logp2, _, _ = preview_evaluate(model, obs, picks)
    assert torch.allclose(logp, logp2, atol=1e-5)


def test_gradients_flow():
    model = small_model().train()
    obs = fake_batch()
    a1, a2, _, _ = act(model, obs)
    logp, _, value, _ = evaluate(model, obs, a1, a2)
    (-logp.mean() + value.pow(2).mean()).backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert sum(g is not None and g.abs().sum().item() > 0 for g in grads) > len(grads) * 0.8


def test_checkpoint_round_trip(tmp_path):
    model = small_model()
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, stage="test")
    loaded, meta = load_checkpoint(path)
    obs = fake_batch()
    torch.manual_seed(1)
    a = act(model, obs, greedy=True)
    b = act(loaded.eval(), obs, greedy=True)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert meta["stage"] == "test"
