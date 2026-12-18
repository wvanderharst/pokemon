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
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.multiprocessing as mp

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


def _build(setup: WorkerSetup, state):
    from .model import ModelConfig, VGCTransformer

    model = VGCTransformer(ModelConfig(**setup.cfg), setup.vocab_sizes).to(setup.device).eval()
    if state is not None:
        model.load_state_dict(state)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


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

        batch = collate(obs_list)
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
            st.decisions += len(obs_list)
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


def branched_play(games, teams, *, concurrency: int, seed: int, learner, branch: dict | None):
    """sim.play, and with `branch` settings, the learner's branch and search points played out after.
    Returns (results, sim stats, branch records, branch sim stats or None).

    Only the games that may be branched or searched are played under the hook (which
    needs poke-env battles to fork); the rest stay on the engine's own observation."""
    from . import sim

    if not branch:
        results, stats = sim.play(games, teams, concurrency=concurrency, seed=seed)
        return results, stats, [], None
    from .branch import Brancher, Support, branch_round

    frac, search_frac = branch["frac"], branch.get("search_frac", 0.0) if branch.get("search_p", 0.0) > 0 else 0.0
    share = max(frac, search_frac)
    rng = random.Random(seed)
    hooked = [g for g in games if rng.random() < share]
    plain = [g for g in games if not any(g is h for h in hooked)]
    support = Support()
    brancher = Brancher([learner], frac=frac / share if share else 0.0, p_turn=branch["p_turn"],
                        max_turns=branch["max_turns"], preview=branch["preview"], support=support, seed=seed,
                        search_frac=search_frac / share if share else 0.0, search_p=branch.get("search_p", 0.0),
                        search_max=branch.get("search_max", 0))
    results, stats = sim.play(hooked, teams, concurrency=concurrency, seed=seed, hook=brancher) if hooked else ([], None)
    if plain:
        res2, st2 = sim.play(plain, teams, concurrency=concurrency, seed=seed + len(hooked))
        results = results + res2
        stats = merge_stats(stats, st2)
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
    while True:
        job = conn.recv()
        if job is None:
            break
        try:
            seed, n_battles, state, members, new_states = job
            model.load_state_dict(state)
            for name in list(league):
                if name not in members:
                    del league[name]
            for name, sd in new_states.items():
                league[name] = sim.make_agent("neural", batcher(_build(setup, sd), name), name=name)
            names = list(league)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            games = sim.mixed_games(setup.mix, n_battles, learner, lambda: league[random.choice(names)] if names else None, builtin)
            results, stats, recs, bstats = branched_play(games, teams, concurrency=setup.concurrency, seed=seed,
                                                         learner=learner, branch=setup.branch)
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
                 remote: bool = False):
        """remote: the workers' network games are played by the learner's process, on its
        device, batched across workers (pass `serve` to run()); the workers keep a local
        copy only for search."""
        if n < 1:
            raise ValueError("need at least one worker")
        threads = threads or max(1, (os.cpu_count() or 1) // n)
        setup = WorkerSetup(model.cfg.to_dict(), dict(model.vocab_sizes), list(teams), dict(mix), concurrency,
                            device, threads, max_batch, dict(branch) if branch else None, remote)
        self.remote = remote
        self.gather_ms = 20.0  # how long the inference server waits for the other workers' requests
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
            serve: dict | None = None):
        """Plays `n_battles` split over the workers (worker w with seed seeds[w]).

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
            conn.send((seeds[w], share[w], state, set(names), new))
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
                rows = b.run_arrays(kind, batch)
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
