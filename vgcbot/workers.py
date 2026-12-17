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

    workers = RolloutWorkers(4, model, teams, mix=..., concurrency=256)
    episodes, results, stats = workers.run(it, model.state_dict(), league, n_battles, seed)
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.multiprocessing as mp

HALF_KEYS = ("mon_x", "move_x", "field_x")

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


def _build(setup: WorkerSetup, state):
    from .model import ModelConfig, VGCTransformer

    model = VGCTransformer(ModelConfig(**setup.cfg), setup.vocab_sizes).to(setup.device).eval()
    if state is not None:
        model.load_state_dict(state)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _half(episodes: list[dict]) -> None:
    """Observations as the trainer stores them (float16), so less goes through the pipe."""
    for ep in episodes:
        for step in ep["steps"]:
            for k in HALF_KEYS:
                step["obs"][k] = step["obs"][k].astype(np.float16)


def _serve(conn, setup: WorkerSetup) -> None:
    torch.set_num_threads(setup.threads)
    from . import sim
    from .batcher import InferenceBatcher

    model = _build(setup, None)
    learner = sim.make_agent("neural", InferenceBatcher(model, max_batch=setup.max_batch), record=True, name="learner")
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
                league[name] = sim.make_agent("neural", InferenceBatcher(_build(setup, sd), max_batch=setup.max_batch), name=name)
            names = list(league)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            games = sim.mixed_games(setup.mix, n_battles, learner, lambda: league[random.choice(names)] if names else None, builtin)
            results, stats = sim.play(games, teams, concurrency=setup.concurrency, seed=seed)
            episodes = learner.player.take_episodes()
            _half(episodes)
            conn.send(("ok", episodes, results, stats))
        except Exception as e:  # report, and stay alive for the next job
            import traceback

            conn.send(("error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}", None, None))


class RolloutWorkers:
    def __init__(self, n: int, model, teams: list[str], *, mix: dict[str, float], concurrency: int,
                 device: str = "cpu", threads: int | None = None, max_batch: int = 512):
        if n < 1:
            raise ValueError("need at least one worker")
        threads = threads or max(1, (os.cpu_count() or 1) // n)
        setup = WorkerSetup(model.cfg.to_dict(), dict(model.vocab_sizes), list(teams), dict(mix), concurrency,
                            device, threads, max_batch)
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

    def run(self, state_dict, league_members: list[tuple[str, object]], n_battles: int, seeds: list[int]):
        """Plays `n_battles` split over the workers (worker w with seed seeds[w]).

        `league_members`: (name, batcher) pairs; a worker is sent a member's
        weights once. Returns (episodes, results, per-worker stats, wall seconds).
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
        errors = []
        for conn in self.conns:
            status, eps, res, st = conn.recv()
            if status != "ok":
                errors.append(eps)
                continue
            episodes += eps
            results += res
            stats.append(st)
        if errors:
            raise RuntimeError("rollout worker failed:\n" + "\n".join(errors))
        return episodes, results, stats, time.perf_counter() - t0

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
