"""Sampling and log-probabilities for batches of decisions.

A battle turn is one joint decision: slot 1's action, then slot 2's action
given slot 1's (with the joint rules applied to slot 2's mask). Its log-prob
is the sum of the two. A team preview is four picks from our six.

act()/preview_act() are used when playing (no gradients); evaluate()/
preview_evaluate() recompute what training needs for stored decisions:
log-probs, entropies, the win-probability value, the opponent-action logits
and the zero-avoiding term (KL from the uniform policy over legal actions,
which Jaxcalibur uses so rarely-right moves never fall to probability 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .actions import N_ACTIONS, N_PICKS, pair_mask
from .encoder import N_OPP_CLASSES
from .model import NEG, VGCTransformer

INT_KEYS = {"tera", "species", "items", "abilities", "moves", "own_active_idx", "target_idx"}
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
    # Gumbel-max: argmax(logits/T + Gumbel noise) is a sample of softmax(logits/T).
    # Elementwise only, so a GPU never waits for the host (Categorical checks its
    # arguments on the host). -log(Exp(1)) is Gumbel; q > 0 keeps masked actions out.
    q = torch.empty_like(logits).exponential_().clamp_(min=1e-30)
    return (logits / max(temperature, 1e-4) - q.log()).argmax(-1)


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits, -1)
    return -(logp.exp() * logp).sum(-1)


def _logp(logits: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits, -1).gather(1, a.unsqueeze(1)).squeeze(1)


def kl_from_uniform(masked_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL(uniform over legal actions || policy) per row; 0 when the policy is uniform."""
    logp = F.log_softmax(masked_logits, -1)
    n = mask.sum(-1).clamp(min=1).to(logp.dtype)
    mean_logp = (logp * mask.to(logp.dtype)).sum(-1) / n
    return -torch.log(n) - mean_logp


def opp_loss(opp_logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cross-entropy of the opponent-action head over known labels (-1 = unknown).

    Returns (loss, number right, number of known labels), all tensors on the
    logits' device: elementwise only, so a GPU never waits for the host here.
    The loss is 0 when no label is known.
    """
    logits = opp_logits.reshape(-1, N_OPP_CLASSES).float()
    y = labels.reshape(-1)
    known = y >= 0
    per = F.cross_entropy(logits, y.clamp(min=0), reduction="none") * known
    n = known.sum()
    loss = per.sum() / n.clamp(min=1)
    hits = ((logits.argmax(-1) == y) & known).sum()
    return loss, hits, n


@dataclass
class TurnEval:
    logp: torch.Tensor  # [B] joint log-prob of the stored actions
    entropy: torch.Tensor  # [B] of the distribution over pairs
    value: torch.Tensor  # [B] win probability
    value_logit: torch.Tensor  # [B]
    zero_avoid: torch.Tensor  # [B] KL from uniform over the legal pairs
    opp_logits: torch.Tensor  # [B, 2, 5]
    joint: torch.Tensor  # [B, 107 * 107] masked logits of the pairs (a1 * 107 + a2)
    critic: torch.Tensor | None = None  # [B, D]: what the value head reads


@dataclass
class PreviewEval:
    logp: torch.Tensor
    entropy: torch.Tensor
    value: torch.Tensor
    value_logit: torch.Tensor
    zero_avoid: torch.Tensor
    scores: torch.Tensor | None = None  # [B, picks, 6]: each pick's scores, given the ones before it
    critic: torch.Tensor | None = None  # [B, D]: what the value head reads


def joint_logits(model: VGCTransformer, h, mv, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """(masked logits [B, 107 * 107] over pairs a1 * 107 + a2, the pair mask flattened)."""
    m = pair_mask(obs["mask"][:, 0], obs["mask"][:, 1]).flatten(1)
    return _masked(model.pair_logits(h, mv, obs).flatten(1), m), m


def split_pair(idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return idx // N_ACTIONS, idx % N_ACTIONS


@torch.no_grad()
def act(model: VGCTransformer, obs: dict[str, torch.Tensor], greedy: bool = False, temperature: float = 1.0):
    """(a1, a2, joint log-prob, win probability) for a batch of turns: both actions at
    once, one draw (or the best pair) from a single softmax over the legal pairs."""
    h, mv = model.encode(obs)
    lj, _ = joint_logits(model, h, mv, obs)
    idx = _sample(lj, greedy, temperature)
    a1, a2 = split_pair(idx)
    return a1, a2, _logp(lj, idx), model.value(h)


def evaluate(model: VGCTransformer, obs: dict[str, torch.Tensor], a1: torch.Tensor, a2: torch.Tensor) -> TurnEval:
    """Everything training needs about stored turn decisions (with gradients)."""
    h, mv = model.encode(obs)
    lj, m = joint_logits(model, h, mv, obs)
    vl = model.value_logit(h)
    return TurnEval(
        logp=_logp(lj, a1 * N_ACTIONS + a2),
        entropy=_entropy(lj),
        value=torch.sigmoid(vl),
        value_logit=vl,
        zero_avoid=kl_from_uniform(lj, m),
        opp_logits=model.opp_action_logits(h, mv, obs),
        joint=lj,
        critic=model.critic(h),
    )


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


def preview_evaluate(model: VGCTransformer, obs: dict[str, torch.Tensor], picks: torch.Tensor) -> PreviewEval:
    h, _ = model.encode(obs)
    B = h.shape[0]
    q = model.preview_start(h)
    avail = obs["preview_mask"].clone()
    logp = torch.zeros(B, device=h.device)
    entropy = torch.zeros(B, device=h.device)
    zero_avoid = torch.zeros(B, device=h.device)
    rows = torch.arange(B, device=h.device)
    scores = []
    for j in range(N_PICKS):
        s = _masked(model.preview_scores(h, q), avail)
        scores.append(s)
        p = picks[:, j]
        logp = logp + _logp(s, p)
        entropy = entropy + _entropy(s)
        zero_avoid = zero_avoid + kl_from_uniform(s, avail)
        avail = avail.clone()
        avail[rows, p] = False
        if j + 1 < N_PICKS:
            q = model.preview_next(h, q, p, j + 1)
    vl = model.value_logit(h)
    return PreviewEval(logp, entropy, torch.sigmoid(vl), vl, zero_avoid, torch.stack(scores, 1), model.critic(h))
