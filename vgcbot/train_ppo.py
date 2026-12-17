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
from .model import ModelConfig, atomic_save, build_model, load_checkpoint, save_checkpoint
from .policy import evaluate, opp_loss, preview_evaluate, to_torch
from .servers import default_showdown_dir, start_local_servers, stop_servers
from .support import ZeroAvoid, support_table, support_usage, usage_rate
from .teams import load_pool, split_pool
from .vocab import Vocab

HALF_KEYS = {"mon_x", "move_x", "field_x"}


def parse_mix(spec: str) -> dict[str, float]:
    mix = {}
    for part in spec.split(","):
        k, v = part.split(":")
        mix[k.strip()] = float(v)
    total = sum(mix.values())
    return {k: v / total for k, v in mix.items()}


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
            if step["kind"] == "turn":
                d["a1"].append(step["a1"])
                d["a2"].append(step["a2"])
                d["opp"].append(step.get("opp", np.full(2, -1, np.int64)))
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


# ------------------------------------------------------------------ update
def ppo_update(model, opt, batches, args, device) -> dict[str, float]:
    model.train()
    stats = defaultdict(list)
    for kind, data in batches:
        if data is None:
            continue
        n = len(data["logp"])
        adv = data["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(args.epochs):
            perm = np.random.permutation(n)
            for s in range(0, n, args.minibatch):
                idx = perm[s : s + args.minibatch]
                if len(idx) < 2:
                    continue
                obs = to_torch({k: v[idx] for k, v in data["obs"].items()}, device)
                old_logp = torch.as_tensor(data["logp"][idx], device=device)
                ret = torch.as_tensor(data["ret"][idx], device=device)
                a = torch.as_tensor(adv[idx], device=device)
                with amp.autocast(device):
                    if kind == "turn":
                        a1 = torch.as_tensor(data["a1"][idx], device=device)
                        a2 = torch.as_tensor(data["a2"][idx], device=device)
                        out = evaluate(model, obs, a1, a2)
                    else:
                        picks = torch.as_tensor(data["picks"][idx], device=device)
                        out = preview_evaluate(model, obs, picks)
                logp, ent = out.logp, out.entropy
                ratio = torch.exp(logp - old_logp)
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                vloss = F.binary_cross_entropy_with_logits(out.value_logit.float(), ret.clamp(0.0, 1.0))
                za = out.zero_avoid.mean()
                loss = pg + args.vf_coef * vloss - args.ent_coef * ent.mean() + args.za_coef * za
                if kind == "turn":
                    labels = torch.as_tensor(data["opp"][idx], device=device)
                    oloss, ohits, on = opp_loss(out.opp_logits, labels)
                    loss = loss + args.opp_coef * oloss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step()
                with torch.no_grad():  # one host sync per minibatch for all the stats
                    names = ["pg", "vloss", "entropy", "zero_avoid", "kl", "clipfrac"]
                    vals = [pg, vloss, ent.mean(), za, (old_logp - logp).mean(),
                            ((ratio - 1).abs() > args.clip).float().mean()]
                    if kind == "turn":
                        names += ["opp_hits", "opp_n"]
                        vals += [ohits, on]
                    got = dict(zip(names, torch.stack([v.detach().float() for v in vals]).tolist()))
                    if kind == "turn":
                        hits, n_known = got.pop("opp_hits"), got.pop("opp_n")
                        if n_known:
                            stats["turn/opp_acc"].append(hits / n_known)
                    for name, v in got.items():
                        stats[f"{kind}/{name}"].append(v)
    return {k: float(np.mean(v)) for k, v in stats.items()}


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


def sim_rollouts(args, learner_agent, league: League, teams: list[str], it: int, builtin: dict):
    """One iteration's battles on pikapro, in this process; returns what rollouts() does, plus the sim stats."""
    from . import sim

    games = sim.mixed_games(parse_mix(args.mix), args.battles_per_iter, learner_agent,
                            lambda: league.sample_agent() if league.members else None, builtin)
    results, stats = sim.play(games, teams, concurrency=args.concurrency, seed=iteration_seed(args.seed, it))
    episodes = learner_agent.player.take_episodes()
    rates = {k: (rate * n, n) for k, (rate, n) in sim.win_rate(results).items()}
    return episodes, rates, stats.seconds, stats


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
    ap.add_argument("--engine", choices=["pikapro", "showdown"], default="pikapro", help="where the battles run")
    ap.add_argument("--concurrency", type=int, default=512, help="pikapro: battles at once (per worker)")
    ap.add_argument("--workers", type=int, default=0, help="pikapro: rollout processes (0: play in this process)")
    ap.add_argument("--worker-device", default="cpu", help="where the workers run the network (cpu, or cuda to share the GPU)")
    ap.add_argument("--ports", type=int, nargs="+", default=[8000], help="showdown: local server ports")
    ap.add_argument("--showdown-dir", default=default_showdown_dir())
    ap.add_argument("--pairs", type=int, default=16, help="showdown: player pairs")
    ap.add_argument("--battles-per-iter", type=int, default=256)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--mix", default="self:0.6,past:0.25,heuristic:0.15")
    ap.add_argument("--league-size", type=int, default=8)
    ap.add_argument("--snapshot-every", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    # Jaxcalibur's zero-avoiding term. At 0.005 it flattened our policy (turn entropy
    # 0.5 -> 1.0 in 40 iterations, and no gain over the BC start), so it is kept small.
    ap.add_argument("--za-coef", type=float, default=0.0005, help="zero-avoiding KL-from-uniform weight")
    ap.add_argument("--za-adapt", action="store_true",
                    help="adapt the zero-avoiding weight to support-move usage (vgcbot/support.py): up while "
                         "usage is under 5%%, down over 15%% or when turn entropy passes 1.1, within [0.0005, 0.005]")
    ap.add_argument("--opp-coef", type=float, default=0.25, help="opponent-action prediction weight")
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
    print(f"model {model.n_params() / 1e6:.2f}M params on {device}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    league = League(args.league_size, device, max_batch=args.max_batch)
    state_path = out / "resume.pt"  # everything needed to continue after the last finished iteration
    za = ZeroAvoid(coef=args.za_coef)
    table, watch = support_table(Vocab.load())
    start = 1
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        for name, path in st["league"]:
            league.add(name, load_checkpoint(path, device)[0], path)
        random.setstate(st["rng"]["python"])
        np.random.set_state(st["rng"]["numpy"])
        torch.set_rng_state(st["rng"]["torch"].cpu())
        start = st["iter"] + 1
        if "za" in st:
            za = ZeroAvoid(**st["za"])
        log_path = out / "log.jsonl"
        if log_path.exists():  # drop rows of iterations after the saved state
            rows = [r for r in log_path.read_text().splitlines() if r and json.loads(r)["iter"] < start]
            log_path.write_text("".join(r + "\n" for r in rows))
        print(f"resuming after iteration {st['iter']}/{args.iters}, league {[n for n, _ in st['league']]}", flush=True)
        if start > args.iters:
            print("nothing left to do", flush=True)
            return
    elif args.init:
        league.add("init", model, args.init)
    learner = InferenceBatcher(model, max_batch=args.max_batch)

    teams, _ = split_pool(load_pool(args.teams), args.holdout_teams)
    procs, learner_agent, builtin, workers = [], None, {}, None
    if args.engine == "pikapro":
        from . import sim

        teams = sim.usable_teams(teams)
        if args.workers > 0:
            from .workers import RolloutWorkers

            workers = RolloutWorkers(args.workers, model, teams, mix=parse_mix(args.mix), concurrency=args.concurrency,
                                     device=str(pick_device(args.worker_device)), max_batch=args.max_batch)
        else:
            learner_agent = sim.make_agent("neural", learner, record=True, name="learner")
    else:
        procs = start_local_servers(args.showdown_dir, args.ports, log_dir=out)
    log = open(out / "log.jsonl", "a")
    try:
        for it in range(start, args.iters + 1):
            t0 = time.time()
            learner.stats.forward_passes = learner.stats.decisions = 0
            extra, mean_batch, n_games = {}, None, None
            if workers is not None:
                seeds = [iteration_seed(args.seed, it, w) for w in range(workers.n)]
                episodes, res, wstats, wall = workers.run(model.state_dict(), league.members, args.battles_per_iter, seeds)
                results = {k: (rate * n, n) for k, (rate, n) in sim.win_rate(res).items()}
                extra = {k: sum(getattr(st, a) for st in wstats) for k, a in
                         (("sim_errors", "errors"), ("sim_fallbacks", "fallbacks"), ("sim_rejected", "rejected"))}
                mean_batch = sum(st.neural_decisions for st in wstats) / max(sum(st.forward_passes for st in wstats), 1)
                n_games = sum(st.games for st in wstats)
            elif args.engine == "pikapro":
                episodes, results, wall, sstats = sim_rollouts(args, learner_agent, league, teams, it, builtin)
                extra = {"sim_errors": sstats.errors, "sim_fallbacks": sstats.fallbacks, "sim_rejected": sstats.rejected}
                n_games = sstats.games
            else:
                episodes, results, wall = asyncio.run(rollouts(args, learner, league, teams, it))
            turns, previews = build_batches(episodes, args.gamma, args.lam, args.shaping)
            support = {}
            if turns is not None:
                chances, uses = support_usage(turns, table)
                rate = usage_rate(chances, uses)
                support = {"rate": None if rate is None else round(rate, 4),
                           **{name: [int(uses[i]), int(chances[i])] for i, name in watch.items() if chances[i]}}
            if args.za_adapt:
                args.za_coef = za.coef
            t1 = time.time()
            stats = ppo_update(model, opt, [("turn", turns), ("preview", previews)], args, device)
            za_used = args.za_coef
            if args.za_adapt:
                za.update(support.get("rate"), stats.get("turn/entropy"))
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
                "za_coef": round(za_used, 6),
                "support": support,
            }
            save_checkpoint(out / "latest.pt", model, stage="ppo", iter=it, format=args.format, engine=args.engine)
            if it % args.snapshot_every == 0:
                snap = out / f"iter_{it:05d}.pt"
                save_checkpoint(snap, model, stage="ppo", iter=it, format=args.format)
                league.add(f"iter_{it}", model, snap)
            atomic_save({"iter": it, "model": model.state_dict(), "opt": opt.state_dict(), "league": league.saved(),
                         "za": za.state(),
                         "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                                 "torch": torch.get_rng_state()}}, state_path)
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            del t0
    finally:
        log.close()
        stop_servers(procs)
        if workers is not None:
            workers.close()


if __name__ == "__main__":
    main()
