"""GPU readiness, checked without a GPU where possible.

- fake CUDA: the model, its sampling and its losses run on FakeTensorMode
  "cuda" tensors (shapes, dtypes and devices only, no values). A fake tensor
  cannot be read on the host, so this also proves the GPU path never stops
  to wait for the host (no boolean indexing, no .item(), no argument checks).
  Without a GPU torch turns CUDA autocast off, so this runs in fp32.
- meta: backward, gradient clipping and an AdamW step on the meta device
  (autograd needs a real CUDA device, so this half runs there).
- bf16 on the CPU (VGCBOT_AMP=bf16): the GPU's mixed precision, run for real
  (this is the test that found the heads' bf16/fp32 scatter mismatch).
- a real GPU, when there is one (skipped otherwise).
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from test_model import fake_batch, small_model
from vgcbot import amp
from vgcbot.actions import N_PICKS, joint_mask_torch
from vgcbot.batcher import InferenceBatcher
from vgcbot.encoder import N_OPP_CLASSES
from vgcbot.model import ModelConfig, build_model
from vgcbot.policy import _sample, act, evaluate, opp_loss, preview_act, preview_evaluate

B = 8


def labels(seed=0):
    rng = np.random.default_rng(seed)
    a1 = torch.as_tensor(rng.integers(0, 4, B))
    a2 = torch.as_tensor(rng.integers(0, 4, B))
    opp = torch.as_tensor(rng.integers(-1, N_OPP_CLASSES, (B, 2)))
    picks = torch.as_tensor(np.tile(np.arange(N_PICKS), (B, 1)))
    return a1, a2, opp, picks


def legal(obs):
    """Stored actions that are legal for this batch (the first legal one per slot)."""
    a1 = obs["mask"][:, 0].float().argmax(-1)
    a2 = joint_mask_torch(obs["mask"][:, 1], a1).float().argmax(-1)
    return a1, a2


def losses(model, obs, a1, a2, opp, picks):
    out = evaluate(model, obs, a1, a2)
    pout = preview_evaluate(model, obs, picks)
    ret = torch.zeros(a1.shape[0], device=a1.device)
    oloss, hits, n = opp_loss(out.opp_logits, opp)
    loss = (-out.logp.mean() + F.binary_cross_entropy_with_logits(out.value_logit.float(), ret)
            + oloss + 1e-3 * out.zero_avoid.mean() - 1e-2 * out.entropy.mean()
            - pout.logp.mean() + F.binary_cross_entropy_with_logits(pout.value_logit.float(), ret))
    return loss, out, hits, n


def test_gumbel_sampling_matches_softmax_and_skips_masked():
    torch.manual_seed(0)
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0, -1e9]]).expand(200_000, 5)
    for t in (1.0, 0.5):
        a = _sample(logits, greedy=False, temperature=t)
        freq = torch.bincount(a, minlength=5).float() / len(a)
        want = torch.softmax(logits[0] / t, -1)
        assert freq[4] == 0  # masked
        assert torch.allclose(freq, want, atol=5e-3), (t, freq, want)
    assert (_sample(logits[:3], greedy=True, temperature=1.0) == 0).all()


@pytest.mark.skipif(not torch.backends.cuda.is_built(), reason="torch was built without CUDA")
def test_fake_cuda_forward_losses_and_sampling():
    cpu_obs = fake_batch(B)
    a1, a2 = legal(cpu_obs)
    _, _, opp, picks = labels()
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        with torch.device("cuda"):
            model = build_model(ModelConfig.small())
        obs = {k: mode.from_tensor(v).to("cuda") for k, v in cpu_obs.items()}
        A1, A2, OPP, PICKS = (mode.from_tensor(x).to("cuda") for x in (a1, a2, opp, picks))
        loss, out, hits, n = losses(model, obs, A1, A2, OPP, PICKS)
        assert loss.device.type == "cuda" and loss.dtype == torch.float32 and loss.dim() == 0
        assert out.opp_logits.shape == (B, 2, N_OPP_CLASSES) and hits.device.type == "cuda"
        with torch.inference_mode():
            for greedy in (False, True):
                b1, b2, logp, v = act(model, obs, greedy, 1.0)
                assert all(x.device.type == "cuda" and x.shape == (B,) for x in (b1, b2, logp, v))
                assert b1.dtype == torch.long and logp.dtype == torch.float32
            p, plogp, pv = preview_act(model, obs, False, 1.0)
            assert p.shape == (B, N_PICKS) and p.device.type == "cuda"


def test_meta_training_step():
    with torch.device("meta"):
        model = build_model(ModelConfig.small())
    obs = {k: v.to("meta") for k, v in fake_batch(B).items()}
    a1, a2, opp, picks = (x.to("meta") for x in labels())
    loss, *_ = losses(model, obs, a1, a2, opp, picks)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    assert all(p.grad is not None for p in model.parameters())


def test_amp_modes(monkeypatch):
    monkeypatch.delenv("VGCBOT_AMP", raising=False)
    monkeypatch.setattr(amp, "cuda_bf16", lambda: True)  # an A100/H100
    assert amp.enabled("cuda") and not amp.enabled("cpu")
    monkeypatch.setattr(amp, "cuda_bf16", lambda: False)  # a T4: fp32
    assert not amp.enabled("cuda")
    monkeypatch.setenv("VGCBOT_AMP", "bf16")
    assert amp.enabled("cuda") and amp.enabled("cpu")
    monkeypatch.setenv("VGCBOT_AMP", "off")
    assert not amp.enabled("cuda") and not amp.enabled("cpu")
    monkeypatch.setenv("VGCBOT_AMP", "fp8")
    with pytest.raises(ValueError):
        amp.enabled("cpu")


def test_bf16_on_cpu_matches_fp32(monkeypatch):
    monkeypatch.setenv("VGCBOT_AMP", "bf16")
    model = small_model()
    obs = fake_batch(B)
    a1, a2 = legal(obs)
    dtypes = set()
    hooks = [m.register_forward_hook(lambda m, i, o: dtypes.add(o.dtype))
             for m in model.modules() if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        ref = evaluate(model, obs, a1, a2)
        assert dtypes == {torch.float32}
        dtypes.clear()
        with amp.autocast("cpu"):
            out = evaluate(model, obs, a1, a2)
    for hook in hooks:
        hook.remove()
    assert dtypes == {torch.bfloat16}  # every matmul really ran in bf16
    assert out.logp.dtype == torch.float32  # heads cast back before softmax
    assert (out.logp.exp() - ref.logp.exp()).abs().max() < 0.05
    assert (out.value - ref.value).abs().max() < 0.05

    batcher = InferenceBatcher(model, greedy=True)
    raw = {k: v.numpy() for k, v in obs.items()}
    rows = batcher.act_batch([{k: v[i] for k, v in raw.items()} for i in range(B)])
    for i, (b1, b2, _, v) in enumerate(rows):
        assert obs["mask"][i, 0, b1]
        assert joint_mask_torch(obs["mask"][i : i + 1, 1], torch.tensor([b1]))[0, b2]
        assert 0 <= v <= 1

    model.train()
    _, _, opp, picks = labels()
    with amp.autocast("cpu"):
        loss, *_ = losses(model, obs, a1, a2, opp, picks)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_real_gpu_matches_cpu():
    model = small_model()
    obs = fake_batch(B)
    a1, a2 = legal(obs)
    with torch.no_grad():
        ref = evaluate(model, obs, a1, a2)
    gpu = small_model().cuda()
    gobs = {k: v.cuda() for k, v in obs.items()}
    with torch.no_grad(), amp.autocast("cuda"):
        out = evaluate(gpu, gobs, a1.cuda(), a2.cuda())
    assert (out.logp.exp().cpu() - ref.logp.exp()).abs().max() < 0.05
    gpu.train()
    _, _, opp, picks = labels()
    opt = torch.optim.AdamW(gpu.parameters(), lr=1e-4)
    with amp.autocast("cuda"):
        loss, *_ = losses(gpu, gobs, a1.cuda(), a2.cuda(), opp.cuda(), picks.cuda())
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("cap, archs, ok", [
    ((6, 1), ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], False),  # GTX 1050 Ti on a CUDA 13 build
    ((6, 1), ["sm_50", "sm_60", "sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"], True),  # on cu126
    ((8, 9), ["sm_80", "sm_86", "sm_90"], True),  # RTX 4090 runs sm_86 code
    ((7, 5), ["sm_75", "sm_80"], True),  # T4
    ((10, 3), ["sm_80", "sm_90", "compute_90"], True),  # newer than the build: PTX
    ((5, 2), ["sm_60", "sm_61", "compute_61"], False),  # older than everything
])
def test_cuda_unsupported_matches_gpu_generations(monkeypatch, cap, archs, ok):
    from vgcbot import arena

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: cap)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: archs)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "a GPU")
    why = arena.cuda_unsupported()
    assert (why is None) == ok
    if not ok:
        assert "cu126" in why
