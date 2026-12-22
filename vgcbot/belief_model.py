"""A learned belief: what the opponent brought and how their Pokémon are built.

The tracker (vgcbot.belief) only rules out: every stat spread and nature the
log has not contradicted stays possible, all equally likely, and every Pokémon on
the opponent's team sheet not yet seen is equally likely to be in the back. Real
players are not uniform: an Incineroar is mostly bulk, a Flutter Mane is fast, a
team with Trick Room leaves its slow attacker in the back. This network learns
those odds, Ataraxos style (a separate belief network next to the policy):

  * back: for each of the opponent's six team-sheet Pokémon, the chance it was
    brought (four of six are);
  * spread: for each opponent Pokémon and each stat, a distribution over the
    tracker's 99 options (stat points 0-32 times the nature's effect on it),
    masked to what the tracker still thinks possible.

It reads the policy's own observation (same encoder, a smaller transformer) and
learns from self-play: the engine knows the truth, so labels cost nothing.

Search uses it where it guessed uniformly before: sim.respec_opponents draws the
copies' back line and spreads from it (set_belief_model).

    python -m vgcbot.belief_model collect --a ckpt:checkpoints/base.pt --games 2000 --out data/belief.npz
    python -m vgcbot.belief_model train --data data/belief.npz --out checkpoints/belief.pt
    python -m vgcbot.belief_model eval --model checkpoints/belief.pt --data data/belief_test.npz
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .belief import (MAX_POINTS, N_OPT, NATURE_NAMES, OPT_N, OPT_P, _NAT_EFFECT, _NATURES, base_species,
                     sample_spread, spread_option, EST_F)
from .encoder import MON_F, MOVE_F
from .model import MON0, ModelConfig, VGCTransformer, atomic_save, upgrade_state_dict, with_forms

BELIEF_ARCH = 1
OPP = slice(MON0 + 6, MON0 + 12)  # hidden tokens of the opponent's six Pokémon
HALF_KEYS = ("mon_x", "move_x", "field_x", "est_x", "dmg_x")


def belief_config() -> ModelConfig:
    """About 3.5M parameters: a third of the policy."""
    return ModelConfig(d_model=192, n_layers=4, n_heads=6, d_ff=384, d_move_vec=64)


class BeliefNet(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None, vocab_sizes: dict[str, int] | None = None):
        super().__init__()
        from .vocab import default_vocab

        self.cfg = cfg or belief_config()
        self.vocab_sizes = vocab_sizes or default_vocab().sizes()
        self.body = VGCTransformer(self.cfg, self.vocab_sizes)
        for name in ("value_head",):  # never used here; keeps the count honest
            if hasattr(self.body, name):
                delattr(self.body, name)
        D = self.cfg.d_model
        self.back_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        self.stat_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 6 * N_OPT))

    def n_params(self) -> int:
        used = [self.back_head, self.stat_head]
        b = self.body
        for name in ("species_emb", "item_emb", "ability_emb", "move_emb", "move_net", "mon_net", "form_net", "side_emb",
                     "move_tok_net", "move_pos", "field_net", "blocks", "out_norm"):
            if hasattr(b, name):
                used.append(getattr(b, name))
        return sum(p.numel() for m in used for p in m.parameters()) + b.query.numel()

    def forward(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """(back logits [B, 6], stat logits [B, 6, 6, N_OPT]) for the opponent's six token slots."""
        h, _ = self.body.encode(obs)
        o = h[:, OPP].float()
        return self.back_head(o).squeeze(-1), self.stat_head(o).view(o.shape[0], 6, 6, N_OPT)


def back_prior_logit(known: torch.Tensor) -> torch.Tensor:
    """logit of the uniform guess (4 - seen) / (6 - seen) for every slot [B, 6]: the back head
    learns how far from it to move."""
    n_seen = known.sum(-1, keepdim=True).float()
    p = ((4 - n_seen) / (6 - n_seen).clamp(min=1)).clamp(1e-3, 1 - 1e-3)
    return torch.log(p / (1 - p)).expand(known.shape)


def save_belief(path, net: BeliefNet, **extra) -> None:
    atomic_save({"arch": BELIEF_ARCH, "config": net.cfg.to_dict(), "vocab_sizes": net.vocab_sizes,
                 "state_dict": net.state_dict(), **extra}, path)


def load_belief(path, device="cpu") -> BeliefNet:
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("arch") != BELIEF_ARCH:
        raise ValueError(f"{path} is not a belief model of version {BELIEF_ARCH}")
    net = BeliefNet(ModelConfig(**ck["config"]), ck["vocab_sizes"])
    sd = {k[5:]: v for k, v in ck["state_dict"].items() if k.startswith("body.")}
    dmg = sd["move_net.0.weight"].shape[1] - net.cfg.d_move - MOVE_F  # fewer before the Mega inputs
    sd = with_forms(upgrade_state_dict(sd, net.cfg, {"move_f": MOVE_F, "mon_f": MON_F, "est_f": EST_F, "dmg_f": dmg}), net.body)
    net.load_state_dict({**ck["state_dict"], **{f"body.{k}": v for k, v in sd.items()}})
    return net.to(device).eval()


# ------------------------------------------------------------------ labels
def side_obs(m, side: int) -> dict[str, np.ndarray]:
    """What `side`'s policy reads in match `m` (fast seat or poke-env), choice helpers dropped."""
    from . import fast as fastobs
    from .encoder import encode_battle
    from .sim import fast_obs

    f = m.feeders[side] if m.feeders else None
    if f is None:
        return fastobs.strip(fast_obs(m, side))
    return encode_battle(f.battle)


def token_species(m, side: int, obs: dict) -> list[str | None]:
    """The base species of each opponent token (obs slots 6-11), from the team sheet."""
    from .vocab import default_vocab

    v = default_vocab()
    by_id = {}
    for name in m.b.sheet_species(1 - side):
        b = base_species(name)
        by_id[v.species_id(b)] = b
        by_id.setdefault(v.species_id(name), b)
    return [by_id.get(int(obs["species"][k])) for k in range(6, 12)]


def _points(ev: int) -> int:
    return 0 if ev == 0 else (ev - 4) // 8 + 1


def _six(stats) -> list[int]:
    return [getattr(stats, k) for k in ("hp", "atk", "def", "spa", "spd", "spe")]


def labels(m, side: int, obs: dict) -> dict[str, np.ndarray] | None:
    """The truth about `side`'s opponent, per opponent token: brought (1/0), whether that
    is already known (seen on the field), each stat's option (-1: not brought), and the
    tracker's possible options [6, 6, N_OPT]."""
    from .sim import belief_of, seen_species

    names = token_species(m, side, obs)
    team = {base_species(mon.species): mon for mon in m.b.state().sides[1 - side].team}
    if len(team) != 4:
        return None  # team preview: nothing brought yet
    seen = seen_species(m, side)
    t = belief_of(m, side)
    back = np.zeros(6, np.int8)
    known = np.zeros(6, bool)
    opt = np.full((6, 6), -1, np.int16)
    poss = np.zeros((6, 6, N_OPT), bool)
    for k, b in enumerate(names):
        if b is None:
            return None
        mon = team.get(b)
        back[k] = mon is not None
        known[k] = b in seen
        poss[k] = t.possible(b)
        if mon is not None:
            o = spread_option([_points(e) for e in _six(mon.evs)], mon.nature)
            if all(poss[k, c, o[c]] for c in range(6)):
                opt[k] = o
    return {"back": back, "known": known, "opt": opt, "poss": np.packbits(poss.reshape(-1))}


def unpack_poss(packed: np.ndarray) -> np.ndarray:
    n = 6 * 6 * N_OPT
    return np.unpackbits(packed, axis=-1)[..., :n].reshape(*packed.shape[:-1], 6, 6, N_OPT).astype(bool)


# ------------------------------------------------------------------ collect
def collect(args) -> None:
    from . import sim
    from .arena import pick_device
    from .teams import load_pool, split_pool

    device = pick_device(args.device)
    train, held = split_pool(load_pool(args.teams), args.holdout_teams)
    teams = sim.usable_teams({"holdout": held, "train": train, "all": train + held}[args.teams_split])
    a = sim._agent_from_spec(args.a, device, greedy=False)
    b = sim._agent_from_spec(args.b or args.a, device, greedy=False)
    rng = random.Random(args.seed)
    rows: list[tuple[dict, dict]] = []

    class Grab:
        def __call__(self, i, m):
            for s in (0, 1):
                if rng.random() >= args.keep:
                    continue
                try:
                    o = side_obs(m, s)
                    lab = labels(m, s, o)
                except Exception:
                    continue
                if lab is not None:
                    rows.append((o, lab))

        def after(self):
            pass

    t0 = time.time()
    _, stats = sim.play([sim.Game(a, b, "belief") for _ in range(args.games)], teams, concurrency=args.concurrency,
                        seed=args.seed, hook=Grab(), fast=sim.fastobs.available())
    out = {}
    for k in rows[0][0]:
        v = np.stack([o[k] for o, _ in rows])
        out[f"obs_{k}"] = v.astype(np.float16) if k in HALF_KEYS else v
    for k in rows[0][1]:
        out[f"lab_{k}"] = np.stack([l[k] for _, l in rows])
    np.savez_compressed(args.out, **out)
    print(json.dumps({"rows": len(rows), "games": args.games, "errors": stats.errors,
                      "seconds": round(time.time() - t0, 1), "out": args.out}), flush=True)


def load_data(paths: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    parts = [np.load(p) for p in paths]
    obs = {k[4:]: np.concatenate([d[k] for d in parts]) for k in parts[0].files if k.startswith("obs_")}
    lab = {k[4:]: np.concatenate([d[k] for d in parts]) for k in parts[0].files if k.startswith("lab_")}
    return obs, lab


# ------------------------------------------------------------------ train
NEG = -1e9


def losses(net: BeliefNet, obs, lab, device) -> dict[str, torch.Tensor]:
    from .policy import to_torch

    o = to_torch(obs, device)
    back_l, stat_l = net(o)
    back = torch.as_tensor(lab["back"], device=device).float()
    known = torch.as_tensor(lab["known"], device=device)
    unknown = ~known
    back_l = back_l + back_prior_logit(known)
    bl = F.binary_cross_entropy_with_logits(back_l, back, reduction="none")
    n_unk = unknown.sum().clamp(min=1)
    back_loss = (bl * unknown).sum() / n_unk
    poss = torch.as_tensor(unpack_poss(lab["poss"]), device=device)
    opt = torch.as_tensor(lab["opt"].astype(np.int64), device=device)  # [B, 6, 6]
    has = opt >= 0
    logits = stat_l.masked_fill(~poss, NEG)
    lp = F.log_softmax(logits, -1)
    nll = -lp.gather(-1, opt.clamp(min=0).unsqueeze(-1)).squeeze(-1)  # [B, 6, 6]
    # the tracker's uniform guess, for comparison: log of the number of options left
    uni = torch.log(poss.sum(-1).clamp(min=1).float())
    n_has = has.sum().clamp(min=1)
    with torch.no_grad():
        pb = torch.sigmoid(back_l)
        acc = (((pb > 0.5).float() == back) * unknown).sum() / n_unk
        # the uniform guess for brought: (4 - seen) / (6 - seen) on each unseen slot
        n_seen = (~unknown).sum(-1, keepdim=True).float()
        prior = ((4 - n_seen) / (6 - n_seen).clamp(min=1)).clamp(1e-3, 1 - 1e-3).expand_as(back)
        bl_uni = (F.binary_cross_entropy(prior, back, reduction="none") * unknown).sum() / n_unk
    return {"loss": back_loss + (nll * has).sum() / n_has,
            "back_nll": back_loss, "back_nll_uniform": bl_uni, "back_acc": acc,
            "stat_nll": (nll * has).sum() / n_has, "stat_nll_uniform": (uni * has).sum() / n_has}


def _batch(obs, lab, idx):
    o = {k: v[idx] for k, v in obs.items()}
    return o, {k: v[idx] for k, v in lab.items()}


def train(args) -> None:
    from .arena import pick_device

    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    obs, lab = load_data(args.data)
    n = len(lab["back"])
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    n_val = min(max(256, n // 20), n // 5)
    val, tr = perm[:n_val], perm[n_val:]
    net = load_belief(args.init, device).train() if args.init else BeliefNet().to(device)
    print(f"belief model {net.n_params() / 1e6:.2f}M params, {len(tr)} train / {len(val)} validation rows on {device}",
          flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(tr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1), pct_start=0.05)
    best = None
    for ep in range(1, args.epochs + 1):
        net.train()
        rng.shuffle(tr)
        t0 = time.time()
        tl = []
        for s in range(0, len(tr), args.batch):
            o, l = _batch(obs, lab, tr[s:s + args.batch])
            with torch.autocast(device_type=str(device).split(":")[0], dtype=torch.bfloat16,
                                enabled=str(device).startswith("cuda")):
                d = losses(net, o, l, device)
            opt.zero_grad(set_to_none=True)
            d["loss"].backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tl.append(float(d["loss"]))
        v = evaluate(net, obs, lab, val, device, args.batch)
        row = {"epoch": ep, "train_loss": round(float(np.mean(tl)), 4), **v, "seconds": round(time.time() - t0, 1)}
        print(json.dumps(row), flush=True)
        if best is None or v["loss"] < best:
            best = v["loss"]
            save_belief(args.out, net, epoch=ep, val=v)


@torch.no_grad()
def evaluate(net, obs, lab, idx, device, batch=512) -> dict[str, float]:
    net.eval()
    acc = {}
    w = 0
    for s in range(0, len(idx), batch):
        o, l = _batch(obs, lab, idx[s:s + batch])
        d = losses(net, o, l, device)
        k = len(idx[s:s + batch])
        for name, v in d.items():
            acc[name] = acc.get(name, 0.0) + float(v) * k
        w += k
    return {k: round(v / max(w, 1), 4) for k, v in acc.items()}


# ------------------------------------------------------------------ sampling
class BeliefSampler:
    """The belief network, ready for search: one forward pass per (battle, side, turn),
    cached; draws mixed with the tracker's uniform guess (`uniform`) so a confident
    mistake never rules anything out."""

    def __init__(self, net: BeliefNet, uniform: float = 0.1, device="cpu", cache: int = 512):
        self.net = net.to(device).eval()
        self.device = device
        self.uniform = uniform
        self._cache: OrderedDict = OrderedDict()
        self.size = cache
        self.calls = self.hits = 0

    @torch.no_grad()
    def predict(self, m, side: int):
        """(species of each opponent token, P(brought) [6], stat option probabilities [6, 6, N_OPT])."""
        from .policy import to_torch

        obs = side_obs(m, side)
        key = (side, obs["species"].tobytes(), obs["mon_x"].tobytes(), obs["est_x"].tobytes(),
               obs["field_x"].tobytes())
        self.calls += 1
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        batch = to_torch({k: v[None] for k, v in obs.items()}, self.device)
        bl, sl = self.net(batch)
        names = token_species(m, side, obs)
        from .sim import seen_species

        seen = seen_species(m, side)
        known = torch.tensor([[n in seen for n in names]], device=self.device)
        bl = bl + back_prior_logit(known)
        out = (names, torch.sigmoid(bl[0]).cpu().numpy().astype(np.float64),
               torch.softmax(sl[0], -1).cpu().numpy().astype(np.float64))
        self._cache[key] = out
        if len(self._cache) > self.size:
            self._cache.popitem(last=False)
        return out

    def pick_back(self, pool: list[str], need: int, p_by_species: dict[str, float], rng) -> list[str]:
        """`need` of `pool` (species not seen), drawn with P(set) proportional to the product of
        odds p / (1 - p): independent chances, conditioned on exactly `need` brought."""
        u = self.uniform
        prior = need / max(len(pool), 1)
        odds = []
        for sp in pool:
            p = (1 - u) * p_by_species.get(sp, prior) + u * prior
            p = min(max(p, 1e-4), 1 - 1e-4)
            odds.append(math.log(p / (1 - p)))
        sets = list(itertools.combinations(range(len(pool)), need))
        w = np.array([sum(odds[i] for i in c) for c in sets])
        w = np.exp(w - w.max())
        c = sets[int(rng.choice(len(sets), p=w / w.sum()))]
        return [pool[i] for i in c]

    def sample_spread(self, a: np.ndarray, probs: np.ndarray, rng) -> tuple[list[int], str]:
        """A legal (stat points, nature) within the tracker's mask `a` [6, N_OPT], drawn from
        `probs` [6, N_OPT] (mixed with uniform over `a`): the nature first, by how likely each
        stat's options under it are, then each stat's points in a random order."""
        u = self.uniform
        q = np.where(a, probs, 0.0)
        q = q / np.maximum(q.sum(1, keepdims=True), 1e-12)
        unif = a / np.maximum(a.sum(1, keepdims=True), 1)
        q = (1 - u) * q + u * unif
        cands, scores = [], []
        for k, eff in enumerate(_NAT_EFFECT):
            eff6 = (1,) + tuple(eff)
            ok = [a[c] & (OPT_N == eff6[c]) for c in range(6)]
            if not all(x.any() for x in ok):
                continue
            mins = [OPT_P[ok[c]].min() for c in range(6)]
            if sum(mins) > MAX_POINTS:
                continue
            cands.append(k)
            scores.append(sum(math.log(max(q[c][ok[c]].sum(), 1e-12)) for c in range(1, 6)))
        if not cands:
            return sample_spread(a, rng)
        s = np.array(scores)
        s = np.exp(s - s.max())
        k = cands[int(rng.choice(len(cands), p=s / s.sum()))]
        eff6 = (1,) + tuple(_NAT_EFFECT[k])
        opts = []
        for c in range(6):
            idx = np.nonzero(a[c] & (OPT_N == eff6[c]))[0]
            opts.append((OPT_P[idx], q[c][idx]))
        mins = np.array([o[0].min() for o in opts])
        pts, used, rest = [0] * 6, 0, int(mins.sum())
        for c in rng.permutation(6):
            rest -= int(mins[c])
            p_, w_ = opts[c]
            ok = p_ <= MAX_POINTS - used - rest
            w = w_[ok]
            pts[c] = int(rng.choice(p_[ok], p=w / w.sum())) if w.sum() > 0 else int(rng.choice(p_[ok]))
            used += pts[c]
        up, down = _NATURES[k]
        return pts, "serious" if up is None else NATURE_NAMES[(up, down)]


_SAMPLER: BeliefSampler | None = None


def set_belief_model(sampler: BeliefSampler | None) -> None:
    """Search draws hidden information from this (None: the tracker's uniform guess)."""
    global _SAMPLER
    _SAMPLER = sampler


def get_belief_model() -> BeliefSampler | None:
    return _SAMPLER


# ------------------------------------------------------------------ main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="play self-play games and keep (observation, truth) rows")
    c.add_argument("--a", required=True, help="ckpt:<path> (or heuristic)")
    c.add_argument("--b", default=None)
    c.add_argument("--games", type=int, default=1000)
    c.add_argument("--keep", type=float, default=0.35, help="share of decisions kept (rows of one game are alike)")
    c.add_argument("--teams", default="data/teams_tournament.packed")
    c.add_argument("--teams-split", choices=["train", "holdout", "all"], default="train")
    c.add_argument("--holdout-teams", type=int, default=50)
    c.add_argument("--concurrency", type=int, default=128)
    c.add_argument("--device", default="auto")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--init", default=None)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--device", default="auto")
    t.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--data", nargs="+", required=True)
    e.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    if args.cmd == "collect":
        collect(args)
    elif args.cmd == "train":
        train(args)
    else:
        from .arena import pick_device

        device = pick_device(args.device)
        net = load_belief(args.model, device)
        obs, lab = load_data(args.data)
        print(json.dumps(evaluate(net, obs, lab, np.arange(len(lab["back"])), device)), flush=True)


if __name__ == "__main__":
    main()
