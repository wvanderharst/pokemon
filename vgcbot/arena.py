"""Running many battles at once on local Showdown servers.

A "pair" is two poke-env players on the same server and the number of
battles they play; all pairs run concurrently on poke-env's event loop.
"""

from __future__ import annotations

import asyncio
import itertools
import math
import time
from dataclasses import dataclass

import torch
from poke_env.player import Player, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.ps_client import AccountConfiguration

from .game import SHOWDOWN_FORMAT
from .batcher import InferenceBatcher
from .player import NeuralPlayer, RecordingHeuristicPlayer
from .servers import local_server
from .teams import PoolTeambuilder

DEFAULT_FORMAT = SHOWDOWN_FORMAT
_names = itertools.count(1)


def unique_account(prefix: str) -> AccountConfiguration:
    """Short unique usernames (Showdown allows 18 characters)."""
    return AccountConfiguration(f"{prefix[:10]}{next(_names)}", None)


@dataclass
class Seat:
    kind: str  # "neural", "heuristic", "teacher", "random"
    batcher: InferenceBatcher | None = None
    record: bool = False


def make_player(seat: Seat, *, port: int, teams: list[str], battle_format: str, concurrent: int, seed: int | None = None) -> Player:
    common = dict(
        battle_format=battle_format,
        team=PoolTeambuilder(teams, seed=seed),
        max_concurrent_battles=concurrent,
        server_configuration=local_server(port),
        accept_open_team_sheet=True,
        log_level=40,
    )
    if seat.kind == "neural":
        assert seat.batcher is not None
        return NeuralPlayer(seat.batcher, record=seat.record, account_configuration=unique_account("nn"), **common)
    if seat.kind == "teacher":
        return RecordingHeuristicPlayer(record=seat.record, account_configuration=unique_account("teach"), **common)
    if seat.kind == "heuristic":
        return SimpleHeuristicsPlayer(account_configuration=unique_account("heur"), **common)
    if seat.kind == "random":
        return RandomPlayer(account_configuration=unique_account("rand"), **common)
    raise ValueError(f"unknown seat kind {seat.kind}")


async def play_pairs(pairs: list[tuple[Player, Player, int]]) -> float:
    """Plays every pair's battles concurrently; returns the wall time."""
    t = time.time()
    await asyncio.gather(*(a.battle_against(b, n_battles=n) for a, b, n in pairs if n > 0))
    return time.time() - t


def wilson(wins: float, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, centre - half, centre + half


OLD_GPU_HELP = (
    "For a GTX 10-series (Pascal) or older card, install torch 2.14 from the CUDA 12.6 index "
    "(the last prebuilt torch with kernels for it): "
    "pip install 'torch==2.14.*' --index-url https://download.pytorch.org/whl/cu126 "
    "(setup.sh does this with TORCH_CUDA=cu126)."
)


def cuda_unsupported(index: int = 0) -> str | None:
    """Why this torch cannot run on the GPU, or None if it can.

    A torch build only carries kernels for some GPU generations: current ones
    (CUDA 13) start at sm_75 (RTX 20-series, T4), so a GTX 10-series card
    (sm_61) is "available" but fails at the first kernel."""
    major, minor = torch.cuda.get_device_capability(index)
    for arch in torch.cuda.get_arch_list():
        kind, _, num = arch.partition("_")
        if not num.isdigit():
            continue
        a_major, a_minor = int(num[:-1]), int(num[-1])
        if kind == "sm" and a_major == major and a_minor <= minor:  # same generation, binary compatible
            return None
        if kind == "compute" and (a_major, a_minor) <= (major, minor):  # PTX, compiled for newer GPUs on load
            return None
    return (
        f"torch {torch.__version__} has no kernels for {torch.cuda.get_device_name(index)} "
        f"(sm_{major}{minor}); this build covers {' '.join(torch.cuda.get_arch_list())}. " + OLD_GPU_HELP
    )


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            why = cuda_unsupported()
            if why is None:
                return torch.device("cuda")
            print(f"warning: {why} Using the CPU.", flush=True)
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and torch.cuda.is_available():
        why = cuda_unsupported(device.index or 0)
        if why is not None:
            raise RuntimeError(why)
    return device
