"""Showdown servers: local ones for training, and where the bot can play.

Training and evaluation run against Showdown servers on this machine
(`node pokemon-showdown start PORT --no-security`). Several servers spread the
simulation over CPU cores; battles are dealt to them round-robin.

Bots are only matched on the public Showdown ladder against players who opted
in with /allowbots, and need a registered bot account; vgc.bot is a ladder
made for bots. Credentials are read from the environment, never stored.
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

from poke_env.ps_client import ServerConfiguration, ShowdownServerConfiguration

LOGIN_SERVER = "https://play.pokemonshowdown.com/action.php?"
VGCBOT = ServerConfiguration("wss://vgc.bot/showdown/websocket", "https://vgc.bot/action.php?")
SHOWDOWN = ShowdownServerConfiguration


def local_server(port: int, host: str = "localhost") -> ServerConfiguration:
    return ServerConfiguration(f"ws://{host}:{port}/showdown/websocket", LOGIN_SERVER)


def _port_open(port: int, host: str = "localhost") -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def start_local_servers(showdown_dir: str | Path, ports: list[int], log_dir: str | Path | None = None) -> list[subprocess.Popen]:
    """Starts a Showdown server on every port that is not already serving."""
    showdown_dir = Path(showdown_dir)
    procs = []
    for port in ports:
        if _port_open(port):
            continue
        log = open(Path(log_dir) / f"showdown_{port}.log", "w") if log_dir else subprocess.DEVNULL
        procs.append(
            subprocess.Popen(
                ["node", "pokemon-showdown", "start", str(port), "--no-security"],
                cwd=showdown_dir, stdout=log, stderr=subprocess.STDOUT,
            )
        )
    deadline = time.time() + 60
    for port in ports:
        while not _port_open(port):
            if time.time() > deadline:
                raise TimeoutError(f"Showdown server on port {port} did not start")
            time.sleep(0.25)
    return procs


def stop_servers(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        p.terminate()
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()


def default_showdown_dir() -> str:
    return os.environ.get("SHOWDOWN_DIR", str(Path(__file__).resolve().parents[1] / "pokemon-showdown"))
