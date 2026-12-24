"""Batched inference for many live battles at once.

Every battle's decision (a turn or a team preview) is put in a queue. The
queue is flushed when it holds `max_batch` requests or `max_wait_ms` after the
first one arrived, and the whole batch goes through the model in one forward
pass on the model's device. This is what keeps a GPU busy: hundreds of
concurrent battles cost a handful of forward passes per round of turns.

All players share poke-env's event loop, so one batcher can serve all of
them; futures are resolved on that loop. The in-process pikapro driver
(sim.py) has no event loop: it collects a round's decisions itself and calls
act_batch / preview_batch.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field

import numpy as np
import torch

from . import amp as amp_lib
from .encoder import collate
from .model import VGCTransformer
from .policy import act, preview_act, to_torch


@dataclass
class BatcherStats:
    forward_passes: int = 0
    decisions: int = 0

    @property
    def mean_batch(self) -> float:
        return self.decisions / max(self.forward_passes, 1)


@dataclass
class _Queue:
    items: list = field(default_factory=list)


NOT_READ = ("mask", "preview_mask", "target_idx")  # by the value


def distinct(batch: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
    """The first of each different position (rows), and each row's place among those; None when all differ.
    Different moves often end in the same position: about a sixth of what a search asks the value of."""
    n = len(next(iter(batch.values())))
    parts = [np.ascontiguousarray(v).view(np.uint8).reshape(n, -1) for k, v in batch.items() if k not in NOT_READ]
    seen: dict[bytes, int] = {}
    first, place = [], np.empty(n, np.int64)
    for i in range(n):
        key = b"".join(p[i].tobytes() for p in parts)
        at = seen.setdefault(key, len(first))
        if at == len(first):
            first.append(i)
        place[i] = at
    return None if len(first) == n else (np.array(first), place)


class InferenceBatcher:
    def __init__(
        self,
        model: VGCTransformer,
        *,
        max_batch: int = 512,
        max_wait_ms: float = 2.0,
        greedy: bool = False,
        temperature: float = 1.0,
        amp: bool = True,
    ):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.max_batch = max_batch
        self.max_wait = max_wait_ms / 1000.0
        self.greedy = greedy
        self.temperature = temperature
        self.amp = amp
        self._turns = _Queue()
        self._previews = _Queue()
        self._handle: asyncio.TimerHandle | None = None
        self.stats = BatcherStats()

    def load_state_dict(self, state_dict) -> None:
        """Swap in new weights (e.g. after a PPO update)."""
        self.model.load_state_dict(state_dict)
        self.model.eval()

    async def act(self, obs: dict[str, np.ndarray]) -> tuple[int, int, float, float]:
        return await self._submit(self._turns, obs)

    async def preview(self, obs: dict[str, np.ndarray]) -> tuple[list[int], float, float]:
        return await self._submit(self._previews, obs)

    async def _submit(self, queue: _Queue, obs):
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        queue.items.append((obs, fut))
        if len(self._turns.items) + len(self._previews.items) >= self.max_batch:
            self._flush()
        elif self._handle is None:
            self._handle = loop.call_later(self.max_wait, self._flush)
        return await fut

    def _autocast(self):
        if self.amp:
            return amp_lib.autocast(self.device)  # bf16 on a GPU (or anywhere with VGCBOT_AMP=bf16)
        return contextlib.nullcontext()

    # Synchronous batches (the in-process pikapro driver calls these directly) -----
    def act_batch(self, obs_list: list[dict[str, np.ndarray]]) -> list[tuple[int, int, float, float]]:
        """(a1, a2, log-prob, win probability) for each observation, in one forward pass
        per `max_batch` of them."""
        return self.run_arrays("turn", collate(obs_list)) if obs_list else []

    def preview_batch(self, obs_list: list[dict[str, np.ndarray]]) -> list[tuple[list[int], float, float]]:
        """(picks, log-prob, win probability) for each team-preview observation."""
        return self.run_arrays("preview", collate(obs_list)) if obs_list else []

    def value_batch(self, obs_list: list[dict[str, np.ndarray]]) -> list[float]:
        """The network's win probability for each observation (no action is chosen)."""
        return self.run_arrays("value", collate(obs_list)) if obs_list else []

    def run_arrays(self, kind: str, batch: dict[str, np.ndarray]) -> list:
        """act_batch ("turn"), preview_batch ("preview") or value_batch ("value") on
        observations already stacked into arrays (vgcbot.workers' inference server
        gets them so), one forward pass per `max_batch` rows."""
        n = len(next(iter(batch.values())))
        if kind == "value" and n > 1 and (d := distinct(batch)) is not None:
            rows = self.run_arrays(kind, {k: v[d[0]] for k, v in batch.items()})
            return [rows[i] for i in d[1]]
        if n > self.max_batch:
            out = []
            for s in range(0, n, self.max_batch):
                out += self.run_arrays(kind, {k: v[s : s + self.max_batch] for k, v in batch.items()})
            return out
        with torch.inference_mode(), self._autocast():
            obs = to_torch(batch, self.device)
            self.stats.forward_passes += 1
            if kind == "turn":
                a1, a2, logp, v = act(self.model, obs, self.greedy, self.temperature)
                self.stats.decisions += n
                return list(zip(a1.tolist(), a2.tolist(), logp.float().tolist(), v.float().tolist()))
            if kind == "preview":
                picks, logp, v = preview_act(self.model, obs, self.greedy, self.temperature)
                self.stats.decisions += n
                return list(zip(picks.tolist(), logp.float().tolist(), v.float().tolist()))
            h, _ = self.model.encode(obs, value_only=True)
            return self.model.value(h).float().tolist()

    def _flush(self) -> None:
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None
        turns, self._turns.items = self._turns.items, []
        previews, self._previews.items = self._previews.items, []
        try:
            for queue, run in ((turns, self.act_batch), (previews, self.preview_batch)):
                if queue:
                    for (_, fut), r in zip(queue, run([o for o, _ in queue])):
                        if not fut.done():
                            fut.set_result(r)
        except Exception as e:  # never leave a battle waiting forever
            for _, fut in turns + previews:
                if not fut.done():
                    fut.set_exception(e)
