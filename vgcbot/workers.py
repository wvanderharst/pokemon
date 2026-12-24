"""Rollout worker processes: pikapro battles on several cores at once.

One process playing battles is held back by Python, not by the engine: per
decision it encodes the battle, poke-env reads the protocol lines, and on a
CPU the network runs too (pikapro itself is a few percent of the time). So
PPO's rollouts are split over worker processes. Each worker keeps a copy of
the learner and of the league, gets the learner's new weights every
iteration, plays its share of the battles with sim.play and sends the
episodes back; the learner trains on all of them, on the GPU if there is one.
Workers run their network on `device` (the CPU by default; on a machine with
a GPU, "cuda" lets them share it).

With `branch` (the settings of vgcbot.branch), each worker also branches some
of the learner's decisions after its battles and sends back the points' records.

    workers = RolloutWorkers(4, model, teams, mix=..., concurrency=256)
    episodes, results, stats, wall, branch = workers.run(model.state_dict(), league, n_battles, seeds)
"""

from __future__ import annotations

import os
from pathlib import Path
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.multiprocessing as mp

from .batcher import distinct

HALF_KEYS = ("mon_x", "move_x", "field_x", "est_x", "dmg_x")

_W: dict = {}  # this worker's state


@dataclass
class WorkerSetup:
    cfg: dict
    vocab_sizes: dict
    teams: list[str]
    mix: dict[str, float]
    concurrency: int
    device: str
    threads: int
    max_batch: int
    branch: dict | None = None
    remote: bool = False  # the network's games ask the learner's process (its GPU) for actions
    belief_log: str | None = None  # directory for the belief model's (observation, truth) rows
    belief_frac: float = 0.0  # share of the network-against-network decisions kept there
    styles: dict | None = None  # {"learner" or a fixed opponent's name: the team style it brings}
    evolve: float | None = None  # fresh team variants every job: this share of the pool stays original
    teach: dict | None = None  # vgcbot.mixed.Mixed's options: solve some of the learner's turns, for it to learn (or play)


def _build(setup: WorkerSetup, state):
    from .model import ModelConfig, VGCTransformer

    model = VGCTransformer(ModelConfig(**setup.cfg), setup.vocab_sizes).to(setup.device).eval()
    if state is not None:
        model.load_state_dict(state)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


PIECE = 128  # rows a worker sends at once


class RemoteBatcher:
    """A worker's batcher whose forward passes for playing (act_batch, preview_batch,
    value_batch) run in the learner's process, on its device, batched with every other
    worker's: see RolloutWorkers' inference server. Everything else (the model itself,
    which search reads directly, greedy copies) is the worker's local `batcher`."""

    def __init__(self, conn, key: str, batcher):
        self._conn, self._key, self._local = conn, key, batcher

    def __getattr__(self, name):
        return getattr(self._local, name)

    def _ask(self, kind: str, obs_list: list[dict]) -> list:
        if not obs_list:
            return []
        from .encoder import collate

        return self.run_arrays(kind, collate(obs_list))

    def run_arrays(self, kind: str, batch: dict) -> list:
        # In pieces: one message with everything the abuser asks about can be more than Windows
        # takes through a pipe (error 1450), eight of them more than a small GPU holds.
        n = len(next(iter(batch.values())))
        if kind == "value" and n > 1 and (d := distinct(batch)) is not None:  # before they go through the pipe
            rows = self.run_arrays(kind, {k: v[d[0]] for k, v in batch.items()})
            return [rows[i] for i in d[1]]
        if n > PIECE:
            return [r for s in range(0, n, PIECE) for r in self.run_arrays(kind, {k: v[s : s + PIECE] for k, v in batch.items()})]
        batch = dict(batch)
        for k in HALF_KEYS:
            if k in batch:
                batch[k] = batch[k].astype(np.float16)
        self._conn.send(("infer", self._key, kind, batch))
        status, rows = self._conn.recv()
        if status != "rows":
            raise RuntimeError(f"inference server: {rows}")
        st = self._local.stats
        st.forward_passes += 1
        if kind != "value":
            st.decisions += len(rows)
        return rows

    def act_batch(self, obs_list):
        return self._ask("turn", obs_list)

    def preview_batch(self, obs_list):
        return self._ask("preview", obs_list)

    def value_batch(self, obs_list):
        return self._ask("value", obs_list)


def _half(episodes: list[dict]) -> None:
    """Observations as the trainer stores them (float16), so less goes through the pipe."""
    for ep in episodes:
        for step in ep["steps"]:
            for k in HALF_KEYS:
                step["obs"][k] = step["obs"][k].astype(np.float16)


class BeliefGrab:
    """A sim.play hook that keeps a share of the decisions of games between two networks
    as (observation, truth) rows for the belief model (vgcbot.belief_model), then hands
    the battle to `inner` (the Brancher), if any."""

    def __init__(self, frac: float, seed: int, inner=None):
        self.frac, self.inner = frac, inner
        self.rng = random.Random(seed ^ 0xBE11EF)
        self.rows: list[tuple[dict, dict]] = []

    def __call__(self, i, m):
        from .belief_model import labels, side_obs

        for s in (0, 1):
            if m.agents[1 - s].batcher is None or m.agents[s].batcher is None or self.rng.random() >= self.frac:
                continue
            try:
                o = side_obs(m, s)
                lab = labels(m, s, o)
            except Exception:
                continue
            if lab is not None:
                self.rows.append((o, lab))
        if self.inner is not None:
            self.inner(i, m)

    def after(self):
        if self.inner is not None and hasattr(self.inner, "after"):
            self.inner.after()

    def save(self, directory: str, name: str, keep: int = 400) -> None:
        """Writes the rows to directory/name.npz; keeps the newest `keep` files there."""
        if not self.rows:
            return
        from .belief_model import HALF_KEYS as BK

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        out = {}
        for k in self.rows[0][0]:
            v = np.stack([o[k] for o, _ in self.rows])
            out[f"obs_{k}"] = v.astype(np.float16) if k in BK else v
        for k in self.rows[0][1]:
            out[f"lab_{k}"] = np.stack([l[k] for _, l in self.rows])
        tmp = d / f"{name}.tmp.npz"
        np.savez_compressed(tmp, **out)
        os.replace(tmp, d / f"{name}.npz")
        files = sorted((f for f in d.glob("*.npz") if ".tmp" not in f.name), key=lambda f: f.stat().st_mtime)
        for f in files[:-keep]:
            f.unlink(missing_ok=True)
        self.rows = []


def branched_play(games, teams, *, concurrency: int, seed: int, learner, branch: dict | None, grab=None, abuser=None,
                  teacher=None):
    """sim.play, and with `branch` settings, the learner's branch and search points played out after.
    Returns (results, sim stats, branch records, branch sim stats or None).

    All games are played at once; the hook branches or searches some of them.
    `grab` (a BeliefGrab) also sees every battle, before the branching."""
    from . import sim

    if not branch:
        if abuser is not None or teacher is not None:
            from .abuser import Hooks

            grab = Hooks(teacher, abuser, grab)
        if grab is not None:
            results, stats = sim.play(games, teams, concurrency=concurrency, seed=seed, hook=grab,
                                      fast=sim.fastobs.available())
        else:
            results, stats = sim.play(games, teams, concurrency=concurrency, seed=seed)
        return results, stats, teacher.records if teacher is not None else [], None
    from .branch import Brancher, Support, branch_round

    if abuser is not None or teacher is not None:
        raise ValueError("--abuse-frac and --teach-p do not go with --branch-frac or --search-frac")
    frac = branch["frac"]
    search_frac = branch.get("search_frac", 0.0) if branch.get("search_p", 0.0) > 0 else 0.0
    support = Support()
    # Every game under the hook, on the engine's own observation (the hook picks the
    # games it branches or searches): one round of decisions for all of them, so the
    # network's batches hold every game's, and the copies are as quick as the games.
    brancher = Brancher([learner], frac=frac, p_turn=branch["p_turn"], max_turns=branch["max_turns"],
                        preview=branch["preview"], support=support, seed=seed, search_frac=search_frac,
                        search_p=branch.get("search_p", 0.0), search_max=branch.get("search_max", 0))
    if grab is not None:
        grab.inner = brancher
    results, stats = sim.play(games, teams, concurrency=concurrency, seed=seed, hook=grab or brancher,
                              fast=sim.fastobs.available())
    recs, bstats = branch_round(brancher.take(), k=branch["options"], playouts=branch["playouts"],
                                horizon=branch["horizon"], preview_horizon=branch["preview_horizon"],
                                concurrency=concurrency, support=support, seed=seed,
                                search_k=branch.get("search_options", 3), search_playouts=branch.get("search_playouts"),
                                search_horizon=branch.get("search_horizon", 1),
                                search_mode=branch.get("search_mode", "sampled"),
                                search_opponent=branch.get("search_opponent", 8))
    return results, stats, recs, bstats


def merge_stats(a, b):
    """Two sim.play calls' SimStats as one (seconds add: they ran one after the other)."""
    if a is None:
        return b
    for k, v in b.__dict__.items():
        if k == "quirks":
            for q, n in v.items():
                a.quirks[q] = a.quirks.get(q, 0) + n
        else:
            setattr(a, k, getattr(a, k) + v)
    return a


def _serve(conn, setup: WorkerSetup) -> None:
    torch.set_num_threads(setup.threads)
    from . import sim
    from .batcher import InferenceBatcher

    model = _build(setup, None)

    def batcher(m, key):
        local = InferenceBatcher(m, max_batch=setup.max_batch)
        return RemoteBatcher(conn, key, local) if setup.remote else local

    learner = sim.make_agent("neural", batcher(model, "learner"), record=True, name="learner")
    league: dict[str, sim.Agent] = {}
    builtin: dict[str, sim.Agent] = {}
    teams = sim.usable_teams(setup.teams)
    from .styles import style_teams

    styles = setup.styles or {}
    learner.teams = style_teams(teams, styles.get("learner"))
    abuse = None
    if setup.mix.get("abuse"):  # the learner's network, choosing its turns by what the learner is about to do
        abuse = builtin["abuse"] = sim.make_agent("neural", batcher(model, "learner"), name="abuse")
        abuse.teams = teams if styles.get("learner") else None
    evolver = None
    if setup.evolve is not None:
        from .team_variants import Evolver

        evolver = Evolver(teams, original=setup.evolve)
    while True:
        job = conn.recv()
        if job is None:
            break
        try:
            seed, n_battles, state, members, new_states, job_pool = job
            model.load_state_dict(state)
            for name in list(league):
                if name not in members:
                    del league[name]
            for name, sd in new_states.items():
                agent = sim.make_agent("neural", batcher(_build(setup, sd), name), name=name)
                if name.startswith("vs:"):  # a fixed opponent: its own kind in the mix
                    agent.teams = style_teams(teams, styles.get(name))
                    builtin[name] = agent
                else:
                    league[name] = agent
            names = list(league)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            games = sim.mixed_games(setup.mix, n_battles, learner, lambda: league[random.choice(names)] if names else None, builtin)
            grab = BeliefGrab(setup.belief_frac, seed) if setup.belief_log and setup.belief_frac > 0 else None
            teacher = None
            if setup.teach:
                from .mixed import Mixed

                teacher = Mixed(learner, seed=seed, threads=setup.threads, **{"near": True, "play": False, **setup.teach})
            abuser = None
            if abuse is not None:
                from .abuser import Abuser

                abuser = Abuser(abuse, learner, seed=seed, threads=setup.threads,
                                known=teacher.known if teacher is not None and teacher.play else None)
            pool = job_pool if job_pool else evolver.pool(seed) if evolver is not None else teams
            results, stats, recs, bstats = branched_play(games, pool, concurrency=setup.concurrency, seed=seed,
                                                         learner=learner, branch=setup.branch, grab=grab, abuser=abuser,
                                                         teacher=teacher)
            if grab is not None:
                try:
                    grab.save(setup.belief_log, f"s{seed}")
                except Exception:
                    pass  # the belief model's data is never worth a failed rollout
            episodes = learner.player.take_episodes()
            _half(episodes)
            _half([{"steps": recs}])
            conn.send(("ok", episodes, results, stats, recs, bstats))
        except Exception as e:  # report, and stay alive for the next job
            import traceback

            conn.send(("error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}", None, None, None, None))


class RolloutWorkers:
    def __init__(self, n: int, model, teams: list[str], *, mix: dict[str, float], concurrency: int,
                 device: str = "cpu", threads: int | None = None, max_batch: int = 512, branch: dict | None = None,
                 remote: bool = False, belief_log: str | None = None, belief_frac: float = 0.0,
                 evolve: float | None = None, styles: dict | None = None, teach: dict | None = None):
        """remote: the workers' network games are played by the learner's process, on its
        device, batched across workers (pass `serve` to run()); the workers keep a local
        copy only for search."""
        if n < 1:
            raise ValueError("need at least one worker")
        threads = threads or max(1, (os.cpu_count() or 1) // n)
        setup = WorkerSetup(model.cfg.to_dict(), dict(model.vocab_sizes), list(teams), dict(mix), concurrency,
                            device, threads, max_batch, dict(branch) if branch else None, remote,
                            belief_log, belief_frac, evolve=evolve, styles=styles, teach=teach)
        self.remote = remote
        self.gather_ms = 4.0  # how long the inference server waits for the other workers' requests
        self.served = {"requests": 0, "passes": 0, "rows": 0, "seconds": 0.0}
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_serve, args=(child, setup), daemon=True)
            p.start()
            self.conns.append(parent)
            self.procs.append(p)
        self.sent: list[set[str]] = [set() for _ in range(n)]

    @property
    def n(self) -> int:
        return len(self.conns)

    def run(self, state_dict, league_members: list[tuple[str, object]], n_battles: int, seeds: list[int],
            serve: dict | None = None, pool: list[str] | None = None):
        """Plays `n_battles` split over the workers (worker w with seed seeds[w]), on `pool`
        (the teams to draw from) when given, else the workers' own.

        `league_members`: (name, batcher) pairs; a worker is sent a member's
        weights once. With remote workers, `serve` ({"learner": batcher, name: batcher})
        answers their forward passes meanwhile. Returns (episodes, results, per-worker stats, wall seconds,
        branch) where branch is (records, per-worker branch stats), empty without
        branching.
        """
        t0 = time.perf_counter()
        state = {k: v.detach().to("cpu") for k, v in state_dict.items()}
        names = [name for name, _ in league_members]
        share = [n_battles // self.n + (1 if w < n_battles % self.n else 0) for w in range(self.n)]
        for w, conn in enumerate(self.conns):
            new = {
                name: {k: v.detach().to("cpu") for k, v in b.model.state_dict().items()}
                for name, b in league_members
                if name not in self.sent[w]
            }
            self.sent[w] = set(names)
            conn.send((seeds[w], share[w], state, set(names), new, pool))
        episodes, results, stats = [], [], []
        recs, bstats = [], []
        errors = []
        for status, eps, res, st, rc, bst in self._collect(serve):
            if status != "ok":
                errors.append(eps)
                continue
            episodes += eps
            results += res
            stats.append(st)
            recs += rc
            if bst is not None:
                bstats.append(bst)
        if errors:
            raise RuntimeError("rollout worker failed:\n" + "\n".join(errors))
        return episodes, results, stats, time.perf_counter() - t0, (recs, bstats)

    def _collect(self, serve: dict | None) -> list[tuple]:
        """Each worker's final message, in worker order. Meanwhile, the inference server:
        every forward pass a worker asks for, batched with what the others asked at the
        same time (same network, same kind) into one pass on the server's device."""
        from multiprocessing.connection import wait

        final: dict[int, tuple] = {}
        index = {id(c): w for w, c in enumerate(self.conns)}
        while len(final) < self.n:
            asks: dict[tuple[str, str], list] = {}
            waiting: set[int] = set()  # workers whose request is in `asks`
            deadline = None
            # Gather until every worker still playing has asked (each waits for its answer,
            # so the batch holds all of them) or `gather_ms` after the first request.
            while True:
                live = [c for w, c in enumerate(self.conns) if w not in final and w not in waiting]
                if not live:
                    break
                timeout = None if deadline is None else max(0.0, deadline - time.perf_counter())
                ready = wait(live, timeout)
                if not ready:
                    break
                for conn in ready:
                    msg = conn.recv()
                    w = index[id(conn)]
                    if msg[0] == "infer":
                        asks.setdefault((msg[1], msg[2]), []).append((conn, msg[3]))
                        waiting.add(w)
                        if deadline is None:
                            deadline = time.perf_counter() + self.gather_ms / 1000.0
                    else:
                        final[w] = msg
            if asks:
                self._serve_batch(asks, serve)
        return [final[w] for w in range(self.n)]

    def _serve_batch(self, asks: dict, serve: dict | None) -> None:
        t0 = time.perf_counter()
        for (key, kind), items in asks.items():
            try:
                if serve is None or key not in serve:
                    raise KeyError(f"no network {key!r} to serve")
                b = serve[key]
                batch = {k: np.concatenate([x[k] for _, x in items]) for k in items[0][1]}
                passes = b.stats.forward_passes
                try:
                    rows = b.run_arrays(kind, batch)
                except torch.OutOfMemoryError:  # something else on the GPU: once more, in small passes
                    torch.cuda.empty_cache()
                    n = len(next(iter(batch.values())))
                    rows = [r for s in range(0, n, 64) for r in b.run_arrays(kind, {k: v[s : s + 64] for k, v in batch.items()})]
                self.served["passes"] += b.stats.forward_passes - passes
                self.served["rows"] += len(rows)
                at = 0
                for conn, x in items:
                    n = len(next(iter(x.values())))
                    conn.send(("rows", rows[at : at + n]))
                    at += n
            except Exception as e:  # tell the workers; they raise and report the job failed
                for conn, _ in items:
                    conn.send(("error", f"{type(e).__name__}: {e}"))
            self.served["requests"] += len(items)
        self.served["seconds"] += time.perf_counter() - t0

    def close(self) -> None:
        for conn in self.conns:
            try:
                conn.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
