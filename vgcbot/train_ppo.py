"""PPO self-play with a small league.

    python -m vgcbot.train_ppo --init runs/bc/bc.pt --battles-per-iter 512 --iters 1000 --out runs/ppo

Each iteration:
  1. rollouts: the learner plays `battles-per-iter` battles at once, split
     over opponent kinds (--mix): itself (both seats learn), frozen past
     snapshots of itself (the league, against strategy cycling), and the
     heuristic bot (an anchor). Every decision of every live battle goes
     through one InferenceBatcher, so the GPU sees large batches.
     The battles run in-process on pikapro (--engine pikapro, the default;
     see sim.py), split over --workers processes (workers.py) to use more
     cores, or on local Showdown servers (--engine showdown --ports ...).
  2. returns: 1 for a win and 0 for a loss at the end (undiscounted, as in
     Jaxcalibur), plus potential-based shaping on the HP balance (it does not
     change which policy is best), then GAE. The value is a win probability.
  3. update: clipped PPO on turns and team previews, with an entropy bonus
     and Jaxcalibur's zero-avoiding term (KL from the uniform policy), the
     value as a win probability (cross-entropy), and the auxiliary loss of
     predicting the opponent's action, on the model's device (bf16 autocast
     on CUDA).
  4. every --snapshot-every iterations the learner joins the league.
  5. with --branch-frac, in that share of the learner's games some decisions
     (the team preview, turns where a support move can be used) are branched:
     the position is copied and played on once per option, a few times each
     (vgcbot/branch.py), and a second loss moves the policy, among the options
     tried, towards those that did better (branch_update).

The design follows what worked for Jaxcalibur, ps-ppo, pokemon-showdown-rl
and the mikumiku/MewsTruck VGC bots: PPO self-play with league opponents,
optionally from a BC warm start.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import amp
from .arena import DEFAULT_FORMAT, Seat, make_player, pick_device, play_pairs
from .batcher import InferenceBatcher
from .encoder import collate
from .model import ModelConfig, add_smolgen, atomic_save, build_model, load_checkpoint, resume_smolgen, save_checkpoint, upgrade_training
from .actions import N_ACTIONS
from .policy import evaluate, joint_logits, opp_loss, preview_evaluate, to_torch
from .servers import default_showdown_dir, start_local_servers, stop_servers
from .support import ZeroAvoid, preview_table, preview_usage, support_table, support_usage, usage_rate
from .teams import load_pool, split_pool
from .vocab import Vocab

HALF_KEYS = {"mon_x", "move_x", "field_x", "est_x", "dmg_x"}


def parse_mix(spec: str) -> dict[str, float]:
    mix = {}
    for part in spec.split(","):
        k, v = part.split(":")
        mix[k.strip()] = float(v)
    total = sum(mix.values())
    return {k: v / total for k, v in mix.items()}


def parse_vs(specs) -> list[tuple[str, str, str | None]]:
    """--vs NAME=CHECKPOINT[@STYLE] -> (label, path, style); the label is "vs:NAME"."""
    out = []
    for spec in specs or []:
        name, _, rest = spec.partition("=")
        path, _, style = rest.partition("@")
        if not name or not path:
            raise SystemExit(f"--vs {spec!r}: expected NAME=CHECKPOINT or NAME=CHECKPOINT@STYLE")
        out.append((f"vs:{name}", path, style or None))
    if len({n for n, _, _ in out}) != len(out):
        raise SystemExit("--vs: names must differ")
    return out


def full_mix(args) -> dict[str, float]:
    """--mix, with the --vs opponents (each its own kind) taking --vs-frac of the games and
    the abuser (vgcbot.abuser) --abuse-frac of all."""
    mix = _mix_with_vs(args)
    if args.abuse_frac <= 0:
        return mix
    return {**{k: v * (1 - args.abuse_frac) for k, v in mix.items()}, "abuse": args.abuse_frac}


def _mix_with_vs(args) -> dict[str, float]:
    vs = parse_vs(args.vs)
    if not vs:
        return parse_mix(args.mix)
    mix = {k: v * (1 - args.vs_frac) for k, v in parse_mix(args.mix).items()} if args.vs_frac < 1 else {}
    return {**mix, **{name: args.vs_frac / len(vs) for name, _, _ in vs}}


def lr_at(args, it: int) -> float:
    """The learning rate of iteration `it`: --lr, going geometrically to --lr-end over
    --lr-decay-iters iterations after --lr-decay-from, then staying there."""
    if args.lr_end is None:
        return args.lr
    f = min(1.0, max(0.0, (it - args.lr_decay_from) / max(args.lr_decay_iters, 1)))
    return args.lr * (args.lr_end / args.lr) ** f


def stop_reached(args, log_path) -> bool:
    """--stop-win-rate: the --vs opponents (or --stop-vs alone) beaten that often, averaged
    over the last --stop-window iterations."""
    if args.stop_win_rate is None:
        return False
    rates = []
    for r in recent_rows(log_path, args.stop_window):
        got = [v for k, v in r.get("win_rate", {}).items()
               if (k == f"vs:{args.stop_vs}" if args.stop_vs else k.startswith("vs:"))]
        rates += [sum(got) / len(got)] if got else []
    return len(rates) == args.stop_window and sum(rates) / len(rates) >= args.stop_win_rate


# ----------------------------------------------------------------- returns
def episode_targets(ep: dict, gamma: float, lam: float, shaping: float) -> list[tuple[dict, float, float]]:
    """(step, advantage, return) for every step of one episode."""
    steps = ep["steps"]
    T = len(steps)
    phis = [s["phi"] for s in steps] + [0.0]  # potential is 0 at the end
    rewards = []
    for t in range(T):
        r = shaping * (gamma * phis[t + 1] - phis[t])
        if t == T - 1:
            r += ep["reward"]
        rewards.append(r)
    values = [s["value"] for s in steps] + [0.0]
    adv = [0.0] * T
    gae = 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    return [(steps[t], adv[t], adv[t] + values[t]) for t in range(T)]


def build_batches(episodes: list[dict], gamma: float, lam: float, shaping: float):
    turns, previews = defaultdict(list), defaultdict(list)
    for ep in episodes:
        for step, adv, ret in episode_targets(ep, gamma, lam, shaping):
            d = turns if step["kind"] == "turn" else previews
            d["obs"].append(step["obs"])
            d["logp"].append(step["logp"])
            d["adv"].append(adv)
            d["ret"].append(ret)
            d["abuse"].append(ep.get("against") == "abuse")
            if step["kind"] == "turn":
                d["a1"].append(step["a1"])
                d["a2"].append(step["a2"])
                d["opp"].append(step.get("opp", np.full(2, -1, np.int64)))
                d["own"].append(not step.get("mixed", False))
            else:
                d["picks"].append(step["picks"])

    def finish(d):
        if not d:
            return None
        obs = collate(d.pop("obs"))
        for k in HALF_KEYS:
            obs[k] = obs[k].astype(np.float16)
        out = {"obs": obs}
        for k, v in d.items():
            out[k] = np.asarray(v, np.int64 if k in ("a1", "a2", "picks", "opp") else np.float32)
        return out

    return finish(turns), finish(previews)


def abuse_values(model, head, episodes: list[dict], device, batch: int = 512) -> int:
    """--abuse-value: the steps of the games against the abuser get the win chance of `head`, which learns from
    those games alone, in place of the one the network gave while it played. How many steps that were."""
    steps = [s for ep in episodes if ep.get("against") == "abuse" for s in ep["steps"]]
    was = model.training
    model.eval()
    # turns and previews apart: their observations need not have the same keys
    for kind in ("turn", "preview"):
        some = [s for s in steps if s["kind"] == kind]
        for i in range(0, len(some), batch):
            part = some[i : i + batch]
            with torch.no_grad(), amp.autocast(device):
                h, _ = model.encode(to_torch(collate([s["obs"] for s in part]), device), value_only=True)
                v = torch.sigmoid(head(model.critic(h)).float()).squeeze(-1).tolist()
            for s, x in zip(part, v):
                s["value"] = x
    model.train(was)
    return len(steps)


@torch.no_grad()
def average_into(avg, model, decay: float) -> None:
    """--average: avg = decay * avg + (1 - decay) * model, over all the weights."""
    for a, p in zip(avg.parameters(), model.parameters()):
        a.lerp_(p.detach().to(a.device, a.dtype), 1 - decay)


def recent_rows(path: Path, n: int) -> list[dict]:
    """The last `n` rows of a log.jsonl."""
    if not path.exists():
        return []
    return [json.loads(r) for r in path.read_text(encoding="utf-8").splitlines()[-n:] if r]


def heuristic_check(model, teams: list[str], n: int, it: int, search: bool = True, mode: str = "sampled",
                    opponent_options: int = 8) -> dict:
    """A check match against the heuristic, not trained on: the policy as it plays in
    training (sampled), `n` games; "best_move": always its most likely choice, as it plays
    people; with `search`, also the same `n` games (same teams and
    seeds) played with the one-turn lookahead (vgcbot.search: the 3 most likely pairs,
    2 playouts each), its own choices greedy. With mode "counted": vgcbot.counted's
    one-turn search instead (4 pairs against the opponent's `opponent_options`)."""
    from . import sim

    net = copy.deepcopy(model).eval()
    b = InferenceBatcher(net, max_batch=512)
    me, heur = sim.make_agent("neural", b, name="check"), sim.make_agent("heuristic")
    results, _ = sim.play([sim.Game(me, heur, "heuristic") for _ in range(n)], teams, concurrency=64,
                          seed=10_000 + it)
    ok = [r for r in results if r.error is None]
    out = {"games": len(ok), "win_rate": round(sum(r.score for r in ok) / max(len(ok), 1), 3)}
    best = sim.make_agent("neural", InferenceBatcher(net, max_batch=512, greedy=True), name="check_best")
    results, _ = sim.play([sim.Game(best, heur, "heuristic") for _ in range(n)], teams, concurrency=64, seed=10_000 + it)
    ok = [r for r in results if r.error is None]
    out["best_move"] = {"games": len(ok), "win_rate": round(sum(r.score for r in ok) / max(len(ok), 1), 3)}
    if search:
        from .search import Lookahead

        g = sim.make_agent("neural", InferenceBatcher(net, max_batch=512, greedy=True), name="check_search")
        if mode == "counted":
            from .counted import CountedLookahead

            hook = CountedLookahead([g], candidates=4, opponent_options=opponent_options, depth=1, seed=it)
        else:
            hook = Lookahead([g], candidates=3, playouts=2, horizon=1, concurrency=256, seed=it)
        results, _ = sim.play([sim.Game(g, heur, "heuristic") for _ in range(n)], teams, concurrency=64,
                              seed=10_000 + it, hook=hook)
        ok = [r for r in results if r.error is None]
        out["search"] = {"games": len(ok), "win_rate": round(sum(r.score for r in ok) / max(len(ok), 1), 3),
                         "changed": round(hook.changed / max(hook.decisions, 1), 3)}
    return out


# ------------------------------------------------------------------ update
def belief_log_args(args, out) -> dict:
    """RolloutWorkers' further options: fresh team variants, the turns to solve (vgcbot.mixed), and the
    belief model's logging (vgcbot.belief_model; rows go to out/belief)."""
    d = {"evolve": args.evolve_teams} if args.evolve_teams is not None else {}
    if args.teach_p > 0:
        d["teach"] = {"p": args.teach_p, "options": args.teach_options, "replies": args.teach_replies}
    if args.mix_play > 0:
        d["teach"] = {"p": args.mix_play, "options": args.teach_options, "replies": args.teach_replies, "play": True, "learn": True}
    if not args.belief_log_frac:
        return d
    return {**d, "belief_log": str(Path(out) / "belief"), "belief_frac": args.belief_log_frac}


def magnet_kl(out_joint: torch.Tensor, magnet, obs) -> torch.Tensor:
    """KL(policy || magnet) per turn over the legal pairs: the pull toward a frozen,
    earlier copy of the policy (R-NaD / Ataraxos style). Unlike the entropy bonus,
    which pulls toward uniform, it only resists moving away from what the policy
    already did, so it damps cycling without flattening the policy."""
    with torch.no_grad():
        h, mv = magnet.encode(obs)
        lq, _ = joint_logits(magnet, h, mv, obs)
        lq = F.log_softmax(lq.float(), -1)
    lp = F.log_softmax(out_joint.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def magnet_coef(args, it: int, since: int) -> float:
    """--magnet-coef / k^--magnet-power, k counting iterations since the magnet was first used."""
    if not args.magnet_coef:
        return 0.0
    return args.magnet_coef / max(1, it - since + 1) ** args.magnet_power


def hold_kl(out, hold, obs, picks=None) -> torch.Tensor:
    """KL(hold || policy) per decision, what --mix-learn value keeps small: over the legal pairs of a turn,
    or (picks) summed over the four picks of a team preview."""
    with torch.no_grad():
        if picks is None:
            h, mv = hold.encode(obs)
            old = joint_logits(hold, h, mv, obs)[0]
        else:
            old = preview_evaluate(hold, obs, picks).scores
        old = F.log_softmax(old.float(), -1)
    kl = (old.exp() * (old - F.log_softmax((out.joint if picks is None else out.scores).float(), -1))).sum(-1)
    return kl if picks is None else kl.sum(-1)


def ppo_update(model, opt, batches, args, device, magnet=None, mcoef: float = 0.0, hold=None, abuse_head=None) -> dict[str, float]:
    """hold (--mix-learn value): a frozen network whose choices, in turns and team previews, the policy keeps
    instead of learning others: only the win chances and the opponent's actions learn.
    abuse_head (--abuse-value): predicts the winner of the games against the abuser, in place of the network's own
    value head, which then learns from the other games alone."""
    model.train()
    params = [p for g in opt.param_groups for p in g["params"]]
    every = max(1, getattr(args, "accumulate", 1))
    stats = defaultdict(list)
    for kind, data in batches:
        if data is None:
            continue
        n = len(data["logp"])
        adv = data["adv"]
        # turns the search chose (--mix-play) teach the value and the opponent's action here; the policy learns
        # their mixes in teach_update, not from the one option that was drawn
        own = data["own"] if "own" in data else np.ones(n, np.float32)
        kept = adv[own > 0] if own.any() else adv
        adv = (adv - kept.mean()) / (kept.std() + 1e-8)
        for _ in range(args.epochs):
            perm = np.random.permutation(n)
            starts = [s for s in range(0, n, args.minibatch) if min(n - s, args.minibatch) >= 2]
            for at, s in enumerate(starts):
                idx = perm[s : s + args.minibatch]
                obs = to_torch({k: v[idx] for k, v in data["obs"].items()}, device)
                old_logp = torch.as_tensor(data["logp"][idx], device=device)
                ret = torch.as_tensor(data["ret"][idx], device=device)
                a = torch.as_tensor(adv[idx], device=device)
                w = torch.as_tensor(own[idx], device=device)
                w = w / w.mean().clamp(min=1.0 / len(idx))  # so that a mean is over the network's own choices
                with amp.autocast(device):
                    if kind == "turn":
                        a1 = torch.as_tensor(data["a1"][idx], device=device)
                        a2 = torch.as_tensor(data["a2"][idx], device=device)
                        out = evaluate(model, obs, a1, a2)
                    else:
                        picks = torch.as_tensor(data["picks"][idx], device=device)
                        out = preview_evaluate(model, obs, picks)
                logp, ent = out.logp, out.entropy
                mkl = None
                ratio = torch.exp(logp - old_logp)
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mul(w).mean()
                vlogit = out.value_logit.float()
                if abuse_head is not None:
                    theirs = torch.as_tensor(data["abuse"][idx], device=device) > 0
                    vlogit = torch.where(theirs, abuse_head(out.critic.float()).squeeze(-1), vlogit)
                each = F.binary_cross_entropy_with_logits(vlogit, ret.clamp(0.0, 1.0), reduction="none")
                vloss = each.mean()
                za = out.zero_avoid.mean()
                za_coef = args.za_coef if kind == "turn" else args.za_preview_coef
                loss = pg + args.vf_coef * vloss - args.ent_coef * (ent * w).mean() + za_coef * za
                hkl = None
                if hold is not None:
                    with amp.autocast(device):
                        hkl = hold_kl(out, hold, obs, None if kind == "turn" else picks).mean()
                    loss = args.vf_coef * vloss + args.hold_coef * hkl
                if kind == "turn":
                    labels = torch.as_tensor(data["opp"][idx], device=device)
                    oloss, ohits, on = opp_loss(out.opp_logits, labels)
                    loss = loss + args.opp_coef * oloss
                    if magnet is not None and mcoef > 0:
                        with amp.autocast(device):
                            mkl = magnet_kl(out.joint, magnet, obs)
                        mkl = mkl.mean()
                        loss = loss + mcoef * mkl
                # --accumulate: one step for the mean of that many minibatches (the last few of an epoch: of what is left)
                if at % every == 0:
                    opt.zero_grad(set_to_none=True)
                sizes = [min(n - x, args.minibatch) for x in starts[at - at % every :][:every]]
                (loss * (len(idx) / sum(sizes))).backward()
                if at % every == every - 1 or at == len(starts) - 1:
                    torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                    opt.step()
                with torch.no_grad():  # one host sync per minibatch for all the stats
                    names = ["pg", "vloss", "entropy", "zero_avoid", "kl", "clipfrac"]
                    vals = [pg, vloss, ent.mean(), za, ((old_logp - logp) * w).mean(),
                            (((ratio - 1).abs() > args.clip).float() * w).mean()]
                    if kind == "turn":
                        names += ["opp_hits", "opp_n"]
                        vals += [ohits, on]
                    if abuse_head is not None:
                        names += ["vloss_own", "vloss_abuse"]
                        vals += [each[~theirs].mean(), each[theirs].mean()]
                    if mkl is not None:
                        names.append("magnet_kl")
                        vals.append(mkl)
                    if hkl is not None:
                        names.append("hold_kl")
                        vals.append(hkl)
                    got = dict(zip(names, torch.stack([v.detach().float() for v in vals]).tolist()))
                    if kind == "turn":
                        hits, n_known = got.pop("opp_hits"), got.pop("opp_n")
                        if n_known:
                            stats["turn/opp_acc"].append(hits / n_known)
                    for name, v in got.items():
                        stats[f"{kind}/{name}"].append(v)
    return {k: float(np.nanmean(v)) for k, v in stats.items() if not np.isnan(v).all()}


# ---------------------------------------------------------- branch points
def _branch_batch(recs: list[dict], kind: str) -> dict | None:
    """One row per option of every point of `kind`, and idx [points, K]: each point's
    rows (-1 where it has fewer than K options); q [points, K]: the options' values."""
    rs = [r for r in recs if r["kind"] == kind]
    if not rs:
        return None
    K = max(len(r["q"]) for r in rs)
    idx = np.full((len(rs), K), -1, np.int64)
    q = np.zeros((len(rs), K), np.float32)
    obs_rows, acts = [], defaultdict(list)
    for p, r in enumerate(rs):
        for j in range(len(r["q"])):
            idx[p, j] = len(obs_rows)
            obs_rows.append(r["obs"])
            q[p, j] = r["q"][j]
            for k in ("a1", "a2") if kind == "turn" else ("picks",):
                acts[k].append(r[k][j])
    obs = collate(obs_rows)
    for k in HALF_KEYS:
        obs[k] = obs[k].astype(np.float16)
    return {"kind": kind, "obs": obs, "idx": idx, "q": q, **{k: np.asarray(v, np.int64) for k, v in acts.items()}}


def _option_logp(model, data: dict, rows: np.ndarray, device) -> torch.Tensor:
    obs = to_torch({k: v[rows] for k, v in data["obs"].items()}, device)
    with amp.autocast(device):
        if data["kind"] == "turn":
            a1 = torch.as_tensor(data["a1"][rows], device=device)
            a2 = torch.as_tensor(data["a2"][rows], device=device)
            out = evaluate(model, obs, a1, a2)
        else:
            out = preview_evaluate(model, obs, torch.as_tensor(data["picks"][rows], device=device))
    return out.logp.float()


def branch_targets(model, recs: list[dict], args, device) -> list[dict]:
    """Before the update (the policy that played): each point's target over its options.

    The target is the policy renormalised over the options tried, reweighted by
    exp(advantage / --branch-temp), with advantage = Q - the mean Q of the point's
    options, clipped to +-(--branch-clip) temperatures. Options that did equally
    well keep their probabilities; one that did 0.1 better (in win probability)
    gains a factor e at temperature 0.1. Bounded, and it only shifts probability
    among the options tried, so a noisy point cannot drive the policy far.
    """
    out = []
    model.eval()
    for kind in ("turn", "preview"):
        data = _branch_batch(recs, kind)
        if data is None:
            continue
        rows = np.arange(int(data["idx"].max()) + 1)
        with torch.no_grad():
            lp = torch.cat([_option_logp(model, data, rows[s : s + args.minibatch], device)
                            for s in range(0, len(rows), args.minibatch)]).cpu().numpy()
        valid = data["idx"] >= 0
        old = np.where(valid, lp[np.clip(data["idx"], 0, None)], -np.inf)
        n = valid.sum(1, keepdims=True)
        mean_q = np.where(valid, data["q"], 0.0).sum(1, keepdims=True) / n
        adv = np.clip((data["q"] - mean_q) / args.branch_temp, -args.branch_clip, args.branch_clip)
        logits = np.where(valid, old + adv, -np.inf)
        logits -= logits.max(1, keepdims=True)
        target = np.exp(logits)
        data["target"] = (target / target.sum(1, keepdims=True)).astype(np.float32)
        out.append(data)
    return out


def branch_update(model, opt, batches: list[dict], args, device) -> dict[str, float]:
    """Cross-entropy from each point's target to the policy renormalised over its options."""
    model.train()
    stats = defaultdict(list)
    for data in batches:
        kind, P, K = data["kind"], len(data["idx"]), data["idx"].shape[1]
        per = max(1, args.minibatch // K)
        for _ in range(args.branch_epochs):
            perm = np.random.permutation(P)
            for s in range(0, P, per):
                pts = perm[s : s + per]
                idx = data["idx"][pts]
                valid = torch.as_tensor(idx >= 0, device=device)
                lp = _option_logp(model, data, idx[idx >= 0], device)
                full = torch.full(idx.shape, -1e9, device=device, dtype=lp.dtype)
                full = full.masked_scatter(valid, lp)
                logq = torch.log_softmax(full, 1).masked_fill(~valid, 0.0)
                target = torch.as_tensor(data["target"][pts], device=device)
                ce = -(target * logq).sum(1).mean()
                opt.zero_grad(set_to_none=True)
                (args.branch_coef * ce).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    ent = -(target * torch.log(target.clamp(min=1e-12))).sum(1).mean()
                    stats[f"branch_{kind}/kl"].append(float(ce - ent))
        stats[f"branch_{kind}/points"].append(P)
    return {k: float(np.mean(v)) for k, v in stats.items()}


def teach_update(model, opt, recs: list[dict], args, device) -> dict[str, float]:
    """The policy learns the mixes vgcbot.mixed calculated: cross-entropy from each mix to the policy
    renormalised over the options that were tried (what it does with the others is PPO's business). Records with
    "mass" (--mix-play) have the others as one more option, which keeps the chance it had: PPO skips those turns."""
    recs = [r for r in recs if r["kind"] == "mix"]
    if len(recs) < 2:
        return {}
    model.train()
    whole = "mass" in recs[0]
    mass = np.array([r.get("mass", 1.0) for r in recs], np.float32)
    K = max(len(r["target"]) for r in recs)
    pairs, target = np.zeros((len(recs), K), np.int64), np.zeros((len(recs), K), np.float32)
    valid = np.zeros((len(recs), K), bool)
    for i, r in enumerate(recs):
        k = len(r["target"])
        pairs[i, :k] = r["a1"] * N_ACTIONS + r["a2"]
        target[i, :k], valid[i, :k] = r["target"], True
    obs = collate([r["obs"] for r in recs])
    kls = []
    for _ in range(args.teach_epochs):
        perm = np.random.permutation(len(recs))
        epoch = []
        for s in range(0, len(recs), args.teach_minibatch):
            idx = perm[s : s + args.teach_minibatch]
            if len(idx) < 2:
                continue
            o = to_torch({k: v[idx] for k, v in obs.items()}, device)
            ok = torch.as_tensor(valid[idx], device=device)
            t = torch.as_tensor(target[idx], device=device)
            with amp.autocast(device):
                h, mv = model.encode(o)
                lj, _ = joint_logits(model, h, mv, o)
            if whole:
                q = F.log_softmax(lj.float(), 1).gather(1, torch.as_tensor(pairs[idx], device=device)).masked_fill(~ok, -1e9)
                rest = torch.log1p(-q.exp().sum(1, keepdim=True).clamp(max=1 - 1e-6))
                left = torch.as_tensor(mass[idx], device=device)[:, None]
                lp, t = torch.cat([q, rest], 1), torch.cat([t * left, 1 - left], 1)
                ok = torch.cat([ok, torch.ones_like(ok[:, :1])], 1)
            else:
                lp = lj.float().gather(1, torch.as_tensor(pairs[idx], device=device)).masked_fill(~ok, -1e9)
            kl = (t * (t.clamp(min=1e-12).log() - F.log_softmax(lp, 1)).masked_fill(~ok, 0.0)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            (args.teach_coef * kl).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            opt.step()
            epoch.append(kl.detach())
        kls.append(float(torch.stack(epoch).mean()))
    return {"teach/points": len(recs), "teach/kl_first": kls[0], "teach/kl": kls[-1],
            # what the network's own odds, and the mix, are worth against their best reply in the tables
            "teach/worst_before": float(np.mean([r["before"] for r in recs])),
            "teach/worst_mix": float(np.mean([r["value"] for r in recs]))}


def branch_settings(args, it: int | None = None) -> dict | None:
    """The branch and search settings at iteration `it` (search only from --search-start on)."""
    from .branch import parse_horizon

    search_frac = args.search_frac if it is None or it >= args.search_start else 0.0
    if args.branch_frac <= 0 and search_frac <= 0:
        return None
    return {"frac": args.branch_frac, "p_turn": args.branch_turn_p, "max_turns": args.branch_turns,
            "preview": not args.no_branch_preview, "options": args.branch_options, "playouts": args.branch_playouts,
            "horizon": parse_horizon(args.branch_horizon), "preview_horizon": parse_horizon(args.branch_preview_horizon),
            "search_frac": search_frac, "search_p": args.search_p, "search_max": args.search_max,
            "search_options": args.search_options, "search_playouts": args.search_playouts,
            "search_horizon": parse_horizon(args.search_horizon), "search_mode": args.search_mode,
            "search_opponent": args.search_opponent_options}


def branch_log(recs: list[dict], bstats: list) -> dict:
    """What the log row says about the branch points: how many, how long, and per option
    (with at least 5 points) the mean advantage over the policy's own choice."""
    if not recs and not bstats:
        return {}
    from .branch import advantages

    adv = {k: [len(v), round(float(np.mean(v)), 4)] for k, v in sorted(advantages(recs).items()) if len(v) >= 5}
    out = {"points": len(recs), "branches": sum(st.games for st in bstats), "errors": sum(st.errors for st in bstats),
           "seconds": round(max((st.seconds for st in bstats), default=0.0), 1), "advantage": adv}
    searched = [r for r in recs if r.get("search")]
    if searched:
        # how often the search's best pair is not the policy's most likely one, and by how much it is better
        best = [int(np.argmax(r["q"])) for r in searched]
        out["search"] = {"points": len(searched), "changed": round(float(np.mean([b != 0 for b in best])), 3),
                         "gain": round(float(np.mean([r["q"].max() - r["q"][0] for r in searched])), 4)}
    return out


# ---------------------------------------------------------------- training
class League:
    """Frozen past snapshots of the learner, each with its batcher (and, for pikapro, its seat)."""

    def __init__(self, size: int, device, max_batch: int = 512):
        self.size = size
        self.device = device
        self.max_batch = max_batch
        self.members: list[tuple[str, InferenceBatcher]] = []
        self.agents: dict[str, object] = {}
        self.paths: dict[str, str] = {}  # where each member's weights are saved, for --resume

    def add(self, name: str, model, path: str | None = None) -> None:
        frozen = copy.deepcopy(model).to(self.device).eval()
        for p in frozen.parameters():
            p.requires_grad_(False)
        self.members.append((name, InferenceBatcher(frozen, max_batch=self.max_batch)))
        if path is not None:
            self.paths[name] = str(path)
        if len(self.members) > self.size:
            old, _ = self.members.pop(0)
            self.agents.pop(old, None)
            self.paths.pop(old, None)

    def saved(self) -> list[tuple[str, str]]:
        return [(name, self.paths[name]) for name, _ in self.members]

    def sample(self) -> tuple[str, InferenceBatcher] | None:
        return random.choice(self.members) if self.members else None

    def sample_agent(self):
        """A random member as a sim.Agent (created once per member)."""
        from .sim import make_agent

        name, batcher = self.sample()
        if name not in self.agents:
            self.agents[name] = make_agent("neural", batcher, name=name)
        return self.agents[name]


class Old:
    """Opponents from the whole run, next to the league's latest: `size` of the snapshots saved in
    `folder` that have left the league, drawn evenly over the run; `draw` replaces the longest
    staying one. A way of playing that beat the learner long ago stays in the games this way."""

    def __init__(self, size: int, folder, load):
        self.size, self.folder, self.load = size, folder, load
        self.members: list[tuple[str, InferenceBatcher]] = []

    def draw(self, league: League) -> None:
        now = {name for name, _ in league.members + self.members}
        saved = {f"iter_{int(p.stem[5:])}": p for p in self.folder.glob("iter_*.pt") if p.stem[5:].isdigit()}
        rest = [n for n in saved if n not in now]
        if self.size < 1 or not rest:
            return
        name = random.choice(rest)
        self.members = [*self.members, (name, self.load(saved[name]))][-self.size :]


def sim_rollouts(args, learner_agent, league: League, teams: list[str], it: int, builtin: dict):
    """One iteration's battles on pikapro, in this process; returns what rollouts() does, plus the sim stats
    and the branch records and stats (empty without --branch-frac)."""
    from . import sim

    from .workers import branched_play

    games = sim.mixed_games(full_mix(args), args.battles_per_iter, learner_agent,
                            lambda: league.sample_agent() if league.members else None, builtin)
    t0 = time.perf_counter()
    results, stats, recs, bstats = branched_play(games, teams, concurrency=args.concurrency, seed=iteration_seed(args.seed, it),
                                                 learner=learner_agent, branch=branch_settings(args, it))
    episodes = learner_agent.player.take_episodes()
    rates = {k: (rate * n, n) for k, (rate, n) in sim.win_rate(results).items()}
    return episodes, rates, time.perf_counter() - t0, stats, recs, [bstats] if bstats is not None else []


def iteration_seed(seed: int, it: int, worker: int = 0) -> int:
    return (seed * 1_000_003 + it * 100_003 + worker * 7_919) % (2**31)


async def rollouts(args, learner: InferenceBatcher, league: League, teams: list[str], it: int):
    mix = parse_mix(args.mix)
    kinds = list(mix)
    n_pairs = args.pairs
    per_pair = max(1, args.battles_per_iter // n_pairs)
    plays, learners, labels = [], [], []
    for i in range(n_pairs):
        kind = random.choices(kinds, weights=[mix[k] for k in kinds])[0]
        if kind == "past" and not league.members:
            kind = "self"
        port = args.ports[i % len(args.ports)]
        seed = it * 1000 + i
        me = make_player(Seat("neural", learner, record=True), port=port, teams=teams, battle_format=args.format, concurrent=per_pair, seed=seed)
        if kind == "self":
            them = make_player(Seat("neural", learner, record=True), port=port, teams=teams, battle_format=args.format, concurrent=per_pair, seed=seed + 500)
            learners.append(them)
            labels.append("self")
            label = "self"
        elif kind == "past":
            name, batcher = league.sample()
            them = make_player(Seat("neural", batcher), port=port, teams=teams, battle_format=args.format, concurrent=per_pair, seed=seed + 500)
            label = "past"
        else:
            them = make_player(Seat(kind), port=port, teams=teams, battle_format=args.format, concurrent=per_pair, seed=seed + 500)
            label = kind
        learners.append(me)
        labels.append(label)
        plays.append((me, them, per_pair))
    wall = await play_pairs(plays)
    episodes = []
    results = defaultdict(lambda: [0, 0])
    for p, label in zip(learners, labels):
        eps = p.take_episodes()
        episodes += eps
        results[label][0] += sum(e["reward"] for e in eps)  # ties count half
        results[label][1] += len(eps)
    for a, b, _ in plays:
        for pl in (a, b):
            await pl.ps_client.stop_listening()
    return episodes, results, wall


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", default=DEFAULT_FORMAT)
    ap.add_argument("--teams", default=None)
    ap.add_argument("--holdout-teams", type=int, default=50)
    ap.add_argument("--init", default=None, help="checkpoint to start from (e.g. the BC model)")
    ap.add_argument("--model", choices=["small", "base", "large"], default="base", help="size when starting from scratch")
    ap.add_argument("--smolgen", type=int, default=0, metavar="WIDTH",
                    help="add the smolgen attention module (vgcbot.model), e.g. 128, to the starting network")
    ap.add_argument("--engine", choices=["pikapro", "showdown"], default="pikapro", help="where the battles run")
    ap.add_argument("--concurrency", type=int, default=512, help="pikapro: battles at once (per worker)")
    ap.add_argument("--abuse-frac", type=float, default=0.0,
                    help="pikapro with --workers: this share of the games against an opponent that knows how likely the "
                         "learner is to play what, and answers that (vgcbot.abuser)")
    ap.add_argument("--workers", type=int, default=0, help="pikapro: rollout processes (0: play in this process)")
    ap.add_argument("--overlap", action="store_true",
                    help="workers play the next iteration's battles while the learner trains (one iteration behind)")
    ap.add_argument("--worker-device", default="cpu", help="where the workers run the network (cpu, or cuda to share the GPU)")
    ap.add_argument("--remote-inference", action="store_true",
                    help="workers: the network's games are played in this process, on its device (the GPU), "
                         "batched across workers; the workers' own copies run only search")
    ap.add_argument("--ports", type=int, nargs="+", default=[8000], help="showdown: local server ports")
    ap.add_argument("--showdown-dir", default=default_showdown_dir())
    ap.add_argument("--pairs", type=int, default=16, help="showdown: player pairs")
    ap.add_argument("--battles-per-iter", type=int, default=256)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--mix", default="self:0.6,past:0.25,heuristic:0.15")
    ap.add_argument("--drop-heuristic-at", type=float, default=None,
                    help="once the win rate against the heuristic, averaged over 5 iterations, reaches this, "
                         "train only against itself and its past selves (pikapro only); a check match against "
                         "the heuristic every --heuristic-check-every iterations keeps measuring it")
    ap.add_argument("--heuristic-check-every", type=int, default=10)
    ap.add_argument("--heuristic-check-games", type=int, default=100)
    ap.add_argument("--no-search-check", action="store_true",
                    help="check against the heuristic without search only (by default also with the one-turn lookahead)")
    ap.add_argument("--vs", nargs="+", metavar="NAME=CKPT[@STYLE]",
                    help="fixed opponents (pikapro only): frozen networks that never leave, e.g. exploiters, or for an "
                         "exploiter the bot it is to beat; with @STYLE one brings only teams of that style "
                         "(vgcbot.styles)")
    ap.add_argument("--vs-frac", type=float, default=0.25, help="share of the games against the --vs opponents (1: all)")
    ap.add_argument("--own-style", default=None, help="the learner brings only teams of this style")
    ap.add_argument("--stop-win-rate", type=float, default=None,
                    help="stop once the --vs opponents are beaten this often, averaged over --stop-window iterations")
    ap.add_argument("--stop-window", type=int, default=5)
    ap.add_argument("--stop-vs", default=None, metavar="NAME", help="--stop-win-rate looks at this --vs opponent only")
    ap.add_argument("--league-size", type=int, default=8)
    ap.add_argument("--league-old", type=int, default=0,
                    help="workers: this many opponents more, from all of the run's saved snapshots (one is replaced "
                         "with every new snapshot)")
    ap.add_argument("--snapshot-every", type=int, default=10)
    ap.add_argument("--magnet-coef", type=float, default=0.0,
                    help="pull toward a frozen earlier copy of the policy (the magnet): KL(policy || magnet) on "
                         "turns with this weight, divided by k^--magnet-power after k iterations (0: off). "
                         "Ataraxos used 0.05 and 0.3")
    ap.add_argument("--magnet-power", type=float, default=0.3)
    ap.add_argument("--magnet-every", type=int, default=50,
                    help="the magnet becomes a copy of the current policy every this many iterations")
    ap.add_argument("--evolve-teams", type=float, default=None, metavar="ORIGINAL",
                    help="workers: a fresh pool every iteration, this share of it the teams as they are and the "
                         "rest each a small step from one (vgcbot.team_variants.evolve: one Pokemon's spread "
                         "changed or one Pokemon replaced, sometimes two or three changes)")
    ap.add_argument("--team-population", action="store_true",
                    help="workers: teams from an evolving population (vgcbot.team_population): the tournament "
                         "teams always, plus variants bred from the teams that win, a few per family")
    ap.add_argument("--pop-extra", type=float, default=0.5, help="variants per original team in a full population")
    ap.add_argument("--pop-family-cap", type=int, default=4, help="variants at most per original team's family")
    ap.add_argument("--pop-every", type=int, default=30,
                    help="a generation every this many iterations (so every team has played enough to judge it)")
    ap.add_argument("--pop-children", type=float, default=0.1, help="share of the population born every generation")
    ap.add_argument("--belief-log-frac", type=float, default=0.0,
                    help="workers keep this share of the decisions of network-against-network games as "
                         "(observation, truth) rows for the belief model, in <out>/belief (0: off)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-end", type=float, default=None,
                    help="the learning rate goes geometrically from --lr to this over --lr-decay-iters iterations "
                         "after iteration --lr-decay-from")
    ap.add_argument("--lr-decay-from", type=int, default=0)
    ap.add_argument("--lr-decay-iters", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--accumulate", type=int, default=1,
                    help="one step per this many minibatches: larger batches than fit on the GPU at once")
    ap.add_argument("--average", type=float, default=0.0, metavar="DECAY",
                    help="keep a running average of the weights (every iteration DECAY of it stays, e.g. 0.9), which plays "
                         "better than any single iteration: <out>/average.pt, and average_NNNNN.pt with every snapshot")
    ap.add_argument("--abuse-value", action="store_true",
                    help="with --abuse-frac: a separate head predicts who wins against the abuser, so that losing those "
                         "games does not make the network think it is behind in even positions")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--ent-coef-start", type=float, default=None,
                    help="entropy bonus at iteration 1, going linearly to --ent-coef over --ent-decay-iters "
                         "(a fresh network explores longer)")
    ap.add_argument("--ent-decay-iters", type=int, default=300)
    # Jaxcalibur's zero-avoiding term. At 0.005 it flattened our policy (turn entropy
    # 0.5 -> 1.0 in 40 iterations, and no gain over the BC start), so it is kept small.
    ap.add_argument("--za-coef", type=float, default=0.0005, help="zero-avoiding KL-from-uniform weight")
    ap.add_argument("--za-adapt", action="store_true",
                    help="adapt the zero-avoiding weight to support-move usage (vgcbot/support.py): up while "
                         "usage is under 5%%, down over 15%% or when turn entropy passes 1.1, within [0.0005, 0.005]")
    ap.add_argument("--za-max-entropy", type=float, default=1.1,
                    help="with --za-adapt: turn entropy above which the weight backs off whatever the usage "
                         "(also applied to a resumed run)")
    ap.add_argument("--za-preview-coef", type=float, default=None,
                    help="the same at team preview (default: --za-coef); with --za-adapt it follows how often the "
                         "bot brings a Pokemon with a support move: up under 40%%, down over 60%%")
    ap.add_argument("--opp-coef", type=float, default=0.25, help="opponent-action prediction weight")
    bp = ap.add_argument_group("branching (vgcbot/branch.py; pikapro only)")
    bp.add_argument("--branch-frac", type=float, default=0.0, help="share of the learner's games to branch in (0: off)")
    bp.add_argument("--branch-turn-p", type=float, default=0.3,
                    help="chance to branch at a turn where a support move can be used (x0.3 when that is only Protect)")
    bp.add_argument("--branch-turns", type=int, default=2, help="at most this many turn points per game")
    bp.add_argument("--no-branch-preview", action="store_true", help="do not branch team previews")
    bp.add_argument("--branch-options", type=int, default=3, help="options per point, the policy's own included")
    bp.add_argument("--branch-playouts", type=int, default=2, help="branches per option")
    bp.add_argument("--branch-horizon", default="2",
                    help="score a turn's branch this many turns later with the value head ('end': play it out)")
    bp.add_argument("--branch-preview-horizon", default="3", help="the same for team previews, from turn 0")
    bp.add_argument("--teach-p", type=float, default=0.0,
                    help="solve this share of the learner's turns as a small game (vgcbot.mixed): the mix that holds "
                         "up best against an opponent who knows it, which the policy then learns (0: off)")
    bp.add_argument("--mix-play", type=float, default=0.0,
                    help="play this share of the learner's turns with that mix (the abuser is told it), learn the win "
                         "chances from those games, and teach the policy the mixes (0: off)")
    bp.add_argument("--mix-learn", choices=["policy", "value"], default="policy",
                    help="with --mix-play: 'policy' teaches the network the mixes (it spread its choices ever wider: "
                         "20 iterations took it from even to 29%% against itself); 'value' leaves the mixing to the "
                         "search: only the win chances and the opponent's actions learn, and the policy (team "
                         "previews too) is held to a frozen copy of the network the run began with (out/hold.pt)")
    bp.add_argument("--hold-coef", type=float, default=1.0, help="how strongly: KL(that copy || policy) times this")
    bp.add_argument("--teach-options", type=int, default=6, help="our options in that game (a few more where they are alike)")
    bp.add_argument("--teach-replies", type=int, default=14, help="theirs: half the likeliest, half drawn from the rest")
    bp.add_argument("--teach-coef", type=float, default=1.0)
    bp.add_argument("--teach-epochs", type=int, default=2)
    bp.add_argument("--teach-minibatch", type=int, default=256)
    bp.add_argument("--search-frac", type=float, default=0.0,
                    help="share of the learner's games with search points (0: off): turn decisions searched one turn "
                         "ahead over the policy's most likely pairs; the branch loss moves the policy towards the best")
    bp.add_argument("--search-p", type=float, default=0.3, help="chance to search each turn decision of such a game")
    bp.add_argument("--search-max", type=int, default=4, help="at most this many search points per game")
    bp.add_argument("--search-options", type=int, default=3, help="the policy's most likely pairs to compare")
    bp.add_argument("--search-playouts", type=int, default=2, help="branches per pair (each a sampled reply)")
    bp.add_argument("--search-horizon", default="1", help="turns before scoring with the value head")
    bp.add_argument("--search-start", type=int, default=0, help="search only from this iteration on")
    bp.add_argument("--search-mode", choices=["sampled", "counted"], default="sampled",
                    help="sampled: each pair played --search-playouts times with sampled replies and random dice; "
                         "counted: against the opponent's likeliest replies, each outcome that matters (a faint or "
                         "not) played once and weighed by its counted chance (vgcbot.counted)")
    bp.add_argument("--search-opponent-options", type=int, default=8, help="counted: the opponent's likeliest pairs")
    bp.add_argument("--branch-coef", type=float, default=1.0, help="weight of the branch (and search) loss")
    bp.add_argument("--branch-temp", type=float, default=0.1, help="advantage temperature, in win probability")
    bp.add_argument("--branch-clip", type=float, default=3.0, help="advantages clipped to this many temperatures")
    bp.add_argument("--branch-epochs", type=int, default=1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--shaping", type=float, default=0.1, help="weight of the HP-balance potential (0 = Jaxcalibur's pure win/loss)")
    ap.add_argument("--max-batch", type=int, default=1024, help="inference batch size")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run in --out from its last finished iteration")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/ppo")
    args = ap.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.init:
        model, _ = load_checkpoint(args.init, device)
    else:
        cfg = {"small": ModelConfig.small, "base": ModelConfig, "large": ModelConfig.large}[args.model]()
        model = build_model(cfg).to(device)
    if args.smolgen:
        model = add_smolgen(model, args.smolgen)
    print(f"model {model.n_params() / 1e6:.2f}M params on {device}", flush=True)
    abuse_head = None
    if args.abuse_value:
        if args.abuse_frac <= 0:
            raise SystemExit("--abuse-value needs --abuse-frac")
        abuse_head = copy.deepcopy(model.value_head)
    if not 0 <= args.average < 1:
        raise SystemExit("--average: from 0 (off) to just under 1")
    average = copy.deepcopy(model).eval().requires_grad_(False) if args.average > 0 else None
    # the abuse head apart: the network's own optimizer state then fits with and without it
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if abuse_head is not None:
        opt.add_param_group({"params": list(abuse_head.parameters())})

    def opponent(path):
        """A saved network to play against; with smolgen if ours has it, as the workers build them alike."""
        m = load_checkpoint(path, device)[0]
        return add_smolgen(m, model.cfg.smolgen) if model.cfg.smolgen else m

    league = League(args.league_size, device, max_batch=args.max_batch)
    state_path = out / "resume.pt"  # everything needed to continue after the last finished iteration
    if args.za_preview_coef is None:
        args.za_preview_coef = args.za_coef
    za = ZeroAvoid(coef=args.za_coef, max_entropy=args.za_max_entropy)
    # preview entropy adds up four picks (uniform: ln 6 + ln 5 + ln 4 + ln 3 = 5.9)
    za_preview = ZeroAvoid(coef=args.za_preview_coef, target_low=0.4, target_high=0.6, max_entropy=4.0)
    table, watch = support_table(Vocab.load())
    ptable = preview_table(table, Vocab.load())
    start = 1
    magnet_state = None  # {"since": first iteration with the magnet, "at": iteration it was copied}
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        moments, extra_group = st["opt"], None
        if len(moments["param_groups"]) > 1:  # the abuse head's, apart from the network's
            n0 = len(moments["param_groups"][0]["params"])
            extra_group = ({i: s for i, s in moments["state"].items() if i >= n0}, moments["param_groups"][1])
            moments = {"state": {i: s for i, s in moments["state"].items() if i < n0}, "param_groups": moments["param_groups"][:1]}
        weights, moments = resume_smolgen(*upgrade_training(st["model"], moments, model), model)
        model.load_state_dict(weights)
        if abuse_head is not None:
            abuse_head.load_state_dict(st.get("abuse_head") or model.value_head.state_dict())
            n1, k = len(moments["param_groups"][0]["params"]), len(list(abuse_head.parameters()))
            group = {**(extra_group[1] if extra_group else moments["param_groups"][0]), "params": list(range(n1, n1 + k))}
            state = {n1 + j: s for j, (_, s) in enumerate(sorted(extra_group[0].items()))} if extra_group else {}
            moments = {"state": {**moments["state"], **state}, "param_groups": [*moments["param_groups"], group]}
        opt.load_state_dict(moments)
        if average is not None:
            average.load_state_dict(st.get("average") or model.state_dict())
        for name, path in st["league"]:
            league.add(name, opponent(path), path)
        random.setstate(st["rng"]["python"])
        np.random.set_state(st["rng"]["numpy"])
        torch.set_rng_state(st["rng"]["torch"].cpu())
        start = st["iter"] + 1
        if "za" in st:
            za = ZeroAvoid(**{**st["za"], "max_entropy": args.za_max_entropy})
        if "za_preview" in st:
            za_preview = ZeroAvoid(**st["za_preview"])
        if st.get("magnet"):
            magnet_state = st["magnet"]
        if st.get("mix"):
            args.mix = st["mix"]  # the heuristic may have been dropped (--drop-heuristic-at)
        log_path = out / "log.jsonl"
        if log_path.exists():  # drop rows of iterations after the saved state
            rows = [r for r in log_path.read_text(encoding="utf-8").splitlines() if r and json.loads(r)["iter"] < start]
            log_path.write_text("".join(r + "\n" for r in rows))
        print(f"resuming after iteration {st['iter']}/{args.iters}, league {[n for n, _ in st['league']]}", flush=True)
        if start > args.iters:
            print("nothing left to do", flush=True)
            return
    elif args.init:
        league.add("init", model, args.init)
    learner = InferenceBatcher(model, max_batch=args.max_batch)

    if args.abuse_frac > 0 and (args.engine != "pikapro" or args.workers < 1 or args.branch_frac > 0 or args.search_frac > 0):
        raise SystemExit("--abuse-frac needs --engine pikapro and --workers, without --branch-frac and --search-frac")
    if args.teach_p > 0 and args.mix_play > 0:
        raise SystemExit("--mix-play teaches already: leave out --teach-p")
    if max(args.teach_p, args.mix_play) > 0 and (args.engine != "pikapro" or args.workers < 1 or args.branch_frac > 0 or args.search_frac > 0):
        raise SystemExit("--teach-p and --mix-play need --engine pikapro and --workers, without --branch-frac and --search-frac")
    if args.mix_learn == "value" and args.mix_play <= 0:
        raise SystemExit("--mix-learn value needs --mix-play")
    if args.mix_learn == "value" and args.magnet_coef > 0:
        raise SystemExit("--mix-learn value holds the policy itself: leave out --magnet-coef")
    if args.vs and args.engine != "pikapro":
        raise SystemExit("--vs needs --engine pikapro")
    def frozen_opponent(path):
        m = opponent(path).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return InferenceBatcher(m, max_batch=args.max_batch)

    old = Old(args.league_old, out, frozen_opponent)
    for _ in range(args.league_old):
        old.draw(league)
    fixed = []  # the --vs opponents, as league members that never leave
    for name, path, _ in parse_vs(args.vs):
        fixed.append((name, frozen_opponent(path)))
    styles = {name: style for name, _, style in parse_vs(args.vs) if style}
    if args.own_style:
        styles["learner"] = args.own_style
    teams, _ = split_pool(load_pool(args.teams), args.holdout_teams)
    procs, learner_agent, builtin, workers = [], None, {}, None
    population = None
    if args.engine == "pikapro":
        from . import sim

        teams = sim.usable_teams(teams)
        if args.team_population and args.workers > 0:
            from .team_population import TeamPopulation

            population = TeamPopulation(teams, extra=args.pop_extra, family_cap=args.pop_family_cap, children=args.pop_children,
                                        seed=args.seed, spread_teams=load_pool("data/teams_meta.packed"))
            pop_path = out / "teams_population.json"
            if args.resume and pop_path.exists():
                population.load(pop_path)
            print(f"team population: {population.summary()}", flush=True)
        if args.workers > 0:
            from .workers import RolloutWorkers

            workers = RolloutWorkers(args.workers, model, teams, mix=full_mix(args), concurrency=args.concurrency,
                                     device=str(pick_device(args.worker_device)), max_batch=args.max_batch,
                                     branch=branch_settings(args, start), remote=args.remote_inference, styles=styles,
                                     **belief_log_args(args, out))
        else:
            from .styles import style_teams

            learner_agent = sim.make_agent("neural", learner, record=True, name="learner")
            learner_agent.teams = style_teams(teams, styles.get("learner"))
            for name, b in fixed:
                builtin[name] = sim.make_agent("neural", b, name=name)
                builtin[name].teams = style_teams(teams, styles.get(name))
    else:
        if args.branch_frac > 0 or args.search_frac > 0:
            raise SystemExit("--branch-frac and --search-frac need --engine pikapro (battles are forked in the engine)")
        procs = start_local_servers(args.showdown_dir, args.ports, log_dir=out)
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    # --overlap: the workers play iteration it+1's battles while the learner trains on it's
    # (with the weights from before that update, one iteration behind; PPO's ratio corrects
    # for it). Their forward passes are served from a frozen copy of those weights.
    executor = pending = None
    serve_learner = learner
    if args.overlap and workers is not None:
        from concurrent.futures import ThreadPoolExecutor

        executor = ThreadPoolExecutor(1, thread_name_prefix="rollout")
        frozen = copy.deepcopy(model).eval()
        for p in frozen.parameters():
            p.requires_grad_(False)
        serve_learner = InferenceBatcher(frozen, max_batch=args.max_batch)

    def rollout(w, i):
        """Iteration i's battles on workers `w`, with the learner's weights as they are now:
        run now, or with --overlap started in the background (a Future)."""
        state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        if serve_learner is not learner:
            serve_learner.model.load_state_dict(state)
        members = league.members + old.members + fixed
        serve = {"learner": serve_learner, **dict(members)} if args.remote_inference else None
        seeds = [iteration_seed(args.seed, i, k) for k in range(w.n)]
        pool = population.pool() if population is not None else None

        def job():
            served0 = dict(w.served)
            out = w.run(state, members, args.battles_per_iter, seeds, serve=serve, pool=pool)
            return out + ({k: w.served[k] - served0[k] for k in served0},)

        return executor.submit(job) if executor is not None else job()

    magnet = hold = None
    if args.mix_learn == "value":
        hold_path = out / "hold.pt"
        if not hold_path.exists():  # a resumed run keeps the one it began with
            save_checkpoint(hold_path, model, stage="hold", iter=start - 1, format=args.format)
        hold = load_checkpoint(hold_path, device)[0].eval()
        for prm in hold.parameters():
            prm.requires_grad_(False)
    try:
        ent_end = args.ent_coef
        for it in range(start, args.iters + 1):
            if stop_reached(args, out / "log.jsonl"):
                print(f"iteration {it - 1}: win rate {args.stop_win_rate} reached, stopping", flush=True)
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(args, it)
            if args.ent_coef_start is not None:
                f = min(1.0, (it - 1) / max(args.ent_decay_iters, 1))
                args.ent_coef = args.ent_coef_start + f * (ent_end - args.ent_coef_start)
            if it == args.search_start and it != start and args.search_frac > 0 and workers is not None:
                print(f"iteration {it}: search on ({args.search_mode})", flush=True)
                workers.close()
                workers = RolloutWorkers(args.workers, model, teams, mix=full_mix(args),
                                         concurrency=args.concurrency, device=str(pick_device(args.worker_device)),
                                         max_batch=args.max_batch, branch=branch_settings(args, it), remote=args.remote_inference, styles=styles,
                                     **belief_log_args(args, out))
            t0 = time.time()
            learner.stats.forward_passes = learner.stats.decisions = 0
            extra, mean_batch, n_games = {}, None, None
            recs, bstats = [], []
            if workers is not None:
                t_wait = time.time()
                if pending is not None and pending[0] == it:
                    episodes, res, wstats, wall, (recs, bstats), d = pending[1].result()
                else:
                    r = rollout(workers, it)
                    episodes, res, wstats, wall, (recs, bstats), d = r.result() if executor is not None else r
                pending = None
                extra_wait = round(time.time() - t_wait, 1)
                results = {k: (rate * n, n) for k, (rate, n) in sim.win_rate(res).items()}
                if population is not None:
                    population.decay()
                    population.record(res)
                    if it % args.pop_every == 0:
                        extra_pop = population.step(it)
                    else:
                        extra_pop = None
                extra = {k: sum(getattr(st, a) for st in wstats) for k, a in
                         (("sim_errors", "errors"), ("sim_fallbacks", "fallbacks"), ("sim_rejected", "rejected"))}
                mean_batch = sum(st.neural_decisions for st in wstats) / max(sum(st.forward_passes for st in wstats), 1)
                if args.overlap:
                    extra["wait_s"] = extra_wait  # how long the learner waited for the battles
                if args.remote_inference:
                    mean_batch = d["rows"] / max(d["passes"], 1)
                    extra["inference"] = {"passes": d["passes"], "requests": d["requests"], "rows": d["rows"],
                                          "seconds": round(d["seconds"], 1)}
                n_games = sum(st.games for st in wstats)
                if population is not None:
                    if extra_pop is not None:
                        extra["teams"] = extra_pop
                    population.save(out / "teams_population.json")
            elif args.engine == "pikapro":
                episodes, results, wall, sstats, recs, bstats = sim_rollouts(args, learner_agent, league, teams, it, builtin)
                extra = {"sim_errors": sstats.errors, "sim_fallbacks": sstats.fallbacks, "sim_rejected": sstats.rejected}
                n_games = sstats.games
            else:
                episodes, results, wall = asyncio.run(rollouts(args, learner, league, teams, it))
            if abuse_head is not None:
                abuse_values(model, abuse_head, episodes, device, args.minibatch)
            turns, previews = build_batches(episodes, args.gamma, args.lam, args.shaping)
            support = {}
            if turns is not None:
                chances, uses = support_usage(turns, table)
                rate = usage_rate(chances, uses)
                support = {"rate": None if rate is None else round(rate, 4),
                           **{name: [int(uses[i]), int(chances[i])] for i, name in watch.items() if chances[i]}}
            if previews is not None:
                have, brought = preview_usage(previews, ptable)
                support["preview"] = [brought, have]
                support["preview_rate"] = round(brought / have, 4) if have >= 30 else None
            if args.za_adapt:
                args.za_coef = za.coef
                args.za_preview_coef = za_preview.coef
            if (executor is not None and it < args.iters and it + 1 != args.search_start):
                pending = (it + 1, rollout(workers, it + 1))  # the next battles, while this update runs
            t1 = time.time()
            taught = [r for r in recs if r["kind"] == "mix"]
            recs = [r for r in recs if r["kind"] != "mix"]
            targets = branch_targets(model, recs, args, device) if recs else []
            mcoef = 0.0
            if args.magnet_coef > 0:
                magnet_path = out / "magnet.pt"
                if magnet_state is None or magnet is None and not magnet_path.exists():
                    magnet_state = {"since": magnet_state["since"] if magnet_state else it, "at": it}
                    save_checkpoint(magnet_path, model, stage="magnet", iter=it, format=args.format)
                elif it - magnet_state["at"] >= args.magnet_every:
                    magnet_state["at"] = it
                    save_checkpoint(magnet_path, model, stage="magnet", iter=it, format=args.format)
                    magnet = None
                if magnet is None:
                    magnet = load_checkpoint(magnet_path, device)[0].eval()
                    for prm in magnet.parameters():
                        prm.requires_grad_(False)
                mcoef = magnet_coef(args, it, magnet_state["since"])
            stats = ppo_update(model, opt, [("turn", turns), ("preview", previews)], args, device,
                               magnet=magnet, mcoef=mcoef, hold=hold, abuse_head=abuse_head)
            if targets:
                stats.update(branch_update(model, opt, targets, args, device))
            if taught and hold is None:
                stats.update(teach_update(model, opt, taught, args, device))
            elif taught:
                stats.update({"teach/points": len(taught), "teach/worst_before": float(np.mean([r["before"] for r in taught])),
                              "teach/worst_mix": float(np.mean([r["value"] for r in taught]))})
            za_used, zap_used = args.za_coef, args.za_preview_coef
            if args.za_adapt:
                za.update(support.get("rate"), stats.get("turn/entropy"))
                za_preview.update(support.get("preview_rate"), stats.get("preview/entropy"))
            n_dec = 0 if turns is None else len(turns["logp"])
            row = {
                "iter": it,
                "episodes": len(episodes),
                "decisions": n_dec,
                "rollout_s": round(wall, 1),
                "update_s": round(time.time() - t1, 1),
                # on Showdown, episodes (a self-play battle gives two)
                "battles_per_s": round((len(episodes) if n_games is None else n_games) / max(wall, 1e-6), 1),
                "mean_batch": round(learner.stats.mean_batch if mean_batch is None else mean_batch, 1),
                "win_rate": {k: round(w / max(n, 1), 3) for k, (w, n) in results.items()},
                **extra,
                **{k: round(v, 4) for k, v in stats.items()},
                "lr": float(f"{lr_at(args, it):.4g}"),
                "ent_coef": round(args.ent_coef, 5),
                "za_coef": round(za_used, 6),
                "za_preview_coef": round(zap_used, 6),
                **({"magnet_coef": round(mcoef, 5), "magnet_at": magnet_state["at"]} if mcoef else {}),
                "support": support,
            }
            if args.branch_frac > 0 or args.search_frac > 0:
                row["branch"] = branch_log(recs, bstats)
            if args.drop_heuristic_at is not None and args.engine == "pikapro":
                heur = "heuristic" in parse_mix(args.mix)
                if heur:
                    recent = [r["win_rate"]["heuristic"] for r in recent_rows(out / "log.jsonl", 4)
                              if "heuristic" in r.get("win_rate", {})]
                    recent.append(row["win_rate"].get("heuristic", 0.0))
                    if len(recent) >= 5 and sum(recent) / len(recent) >= args.drop_heuristic_at:
                        args.mix = ",".join(f"{k}:{v}" for k, v in parse_mix(args.mix).items() if k != "heuristic")
                        row["dropped_heuristic"] = {"mean_win_rate_5": round(sum(recent) / len(recent), 3), "mix": args.mix}
                        print(f"win rate against the heuristic {sum(recent) / len(recent):.3f} over 5 iterations: "
                              f"training against itself only from now on ({args.mix})", flush=True)
                        if workers is not None:
                            if pending is not None:
                                pending[1].exception()  # let the battles under way finish first
                            workers.close()
                            workers = RolloutWorkers(args.workers, model, teams, mix=full_mix(args),
                                                     concurrency=args.concurrency,
                                                     device=str(pick_device(args.worker_device)),
                                                     max_batch=args.max_batch, branch=branch_settings(args, it), remote=args.remote_inference, styles=styles,
                                     **belief_log_args(args, out))
                elif it % args.heuristic_check_every == 0:
                    row["heuristic_check"] = heuristic_check(model, teams, args.heuristic_check_games, it,
                                                             search=not args.no_search_check, mode=args.search_mode,
                                                             opponent_options=args.search_opponent_options)
            if average is not None:
                average_into(average, model, args.average)
                save_checkpoint(out / "average.pt", average, stage="average", iter=it, format=args.format)
            save_checkpoint(out / "latest.pt", model, stage="ppo", iter=it, format=args.format, engine=args.engine)
            if it % args.snapshot_every == 0:
                snap = out / f"iter_{it:05d}.pt"
                save_checkpoint(snap, model, stage="ppo", iter=it, format=args.format)
                league.add(f"iter_{it}", model, snap)
                old.draw(league)
                if average is not None:
                    save_checkpoint(out / f"average_{it:05d}.pt", average, stage="average", iter=it, format=args.format)
            atomic_save({"iter": it, "model": model.state_dict(),
                         "average": None if average is None else average.state_dict(),
                         "abuse_head": None if abuse_head is None else abuse_head.state_dict(), "opt": opt.state_dict(), "league": league.saved(),
                         "za": za.state(), "za_preview": za_preview.state(), "mix": args.mix,
                         "magnet": magnet_state,
                         "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                                 "torch": torch.get_rng_state()}}, state_path)
            row["iter_s"] = round(time.time() - t0, 1)
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            del t0
    finally:
        log.close()
        stop_servers(procs)
        if workers is not None:
            workers.close()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
