"""Sampling and log-probabilities for batches of decisions.

A battle turn is one joint decision: slot 1's action, then slot 2's action
given slot 1's (with the joint rules applied to slot 2's mask). Its log-prob
is the sum of the two. A team preview is four picks from our six.

act()/preview_act() are used when playing (no gradients); evaluate()/
preview_evaluate() recompute log-probs, entropies and values of stored
decisions for PPO and behaviour cloning.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .actions import N_PICKS, joint_mask_torch
from .model import NEG, VGCTransformer

INT_KEYS = {"species", "items", "abilities", "moves", "own_active_idx", "target_idx"}
BOOL_KEYS = {"present", "mask", "preview_mask"}


def to_torch(batch: dict[str, np.ndarray], device: torch.device | str) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in batch.items():
        t = torch.from_numpy(np.ascontiguousarray(v))
        if k in BOOL_KEYS:
            t = t.bool()
        elif k in INT_KEYS:
            t = t.long()
        else:
            t = t.float()
        out[k] = t.to(device, non_blocking=True)
    return out


def _masked(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.float().masked_fill(~mask, NEG)


def _sample(logits: torch.Tensor, greedy: bool, temperature: float) -> torch.Tensor:
    if greedy:
        return logits.argmax(-1)
    return torch.distributions.Categorical(logits=logits / max(temperature, 1e-4)).sample()


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits, -1)
    return -(logp.exp() * logp).sum(-1)


def _logp(logits: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits, -1).gather(1, a.unsqueeze(1)).squeeze(1)


@torch.no_grad()
def act(model: VGCTransformer, obs: dict[str, torch.Tensor], greedy: bool = False, temperature: float = 1.0):
    h, mv = model.encode(obs)
    l1 = _masked(model.slot_logits(h, mv, obs, 0), obs["mask"][:, 0])
    a1 = _sample(l1, greedy, temperature)
    m2 = joint_mask_torch(obs["mask"][:, 1], a1)
    l2 = _masked(model.slot_logits(h, mv, obs, 1, prev_action=a1), m2)
    a2 = _sample(l2, greedy, temperature)
    logp = _logp(l1, a1) + _logp(l2, a2)
    return a1, a2, logp, model.value(h)


def evaluate(model: VGCTransformer, obs: dict[str, torch.Tensor], a1: torch.Tensor, a2: torch.Tensor):
    """Log-prob, entropy and value of stored turn decisions (with gradients)."""
    h, mv = model.encode(obs)
    l1 = _masked(model.slot_logits(h, mv, obs, 0), obs["mask"][:, 0])
    m2 = joint_mask_torch(obs["mask"][:, 1], a1)
    l2 = _masked(model.slot_logits(h, mv, obs, 1, prev_action=a1), m2)
    logp = _logp(l1, a1) + _logp(l2, a2)
    entropy = _entropy(l1) + _entropy(l2)
    return logp, entropy, model.value(h), (l1, l2)


@torch.no_grad()
def preview_act(model: VGCTransformer, obs: dict[str, torch.Tensor], greedy: bool = False, temperature: float = 1.0):
    h, _ = model.encode(obs)
    B = h.shape[0]
    q = model.preview_start(h)
    avail = obs["preview_mask"].clone()
    picks = torch.zeros(B, N_PICKS, dtype=torch.long, device=h.device)
    logp = torch.zeros(B, device=h.device)
    rows = torch.arange(B, device=h.device)
    for j in range(N_PICKS):
        s = _masked(model.preview_scores(h, q), avail)
        p = _sample(s, greedy, temperature)
        logp = logp + _logp(s, p)
        picks[:, j] = p
        avail[rows, p] = False
        if j + 1 < N_PICKS:
            q = model.preview_next(h, q, p, j + 1)
    return picks, logp, model.value(h)


def preview_evaluate(model: VGCTransformer, obs: dict[str, torch.Tensor], picks: torch.Tensor):
    h, _ = model.encode(obs)
    B = h.shape[0]
    q = model.preview_start(h)
    avail = obs["preview_mask"].clone()
    logp = torch.zeros(B, device=h.device)
    entropy = torch.zeros(B, device=h.device)
    rows = torch.arange(B, device=h.device)
    for j in range(N_PICKS):
        s = _masked(model.preview_scores(h, q), avail)
        p = picks[:, j]
        logp = logp + _logp(s, p)
        entropy = entropy + _entropy(s)
        avail = avail.clone()
        avail[rows, p] = False
        if j + 1 < N_PICKS:
            q = model.preview_next(h, q, p, j + 1)
    return logp, entropy, model.value(h)
