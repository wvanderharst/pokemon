"""The browser-play command: `python -m vgcbot.play` starts a local Showdown server and
accepts a challenge from anyone (here a scripted player standing in for a person in the
browser). Skipped when Showdown is not installed."""

import asyncio
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from poke_env.player import RandomPlayer
from poke_env.ps_client import AccountConfiguration

from vgcbot.play import DEFAULT_CKPT
from vgcbot.servers import default_showdown_dir, local_server
from vgcbot.teams import PoolTeambuilder, load_pool

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (Path(default_showdown_dir()) / "pokemon-showdown").exists(), reason="Showdown is not installed"
)


class Person(RandomPlayer):
    """A scripted player that also keeps the battle chat."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chat: list[str] = []

    async def _handle_battle_message(self, split_messages):
        for m in split_messages:
            if len(m) > 2 and m[1] in ("c", "c:"):
                self.chat.append(m[-1])
        return await super()._handle_battle_message(split_messages)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


SHIPPED = sorted((ROOT / "checkpoints").glob("*.pt"))


def test_the_default_bot_ships():
    assert DEFAULT_CKPT.exists() and DEFAULT_CKPT in SHIPPED


@pytest.mark.parametrize("ckpt", SHIPPED, ids=[c.stem for c in SHIPPED])
def test_play_in_browser_accepts_a_challenge_from_anyone(ckpt):
    port = free_port()
    bot = subprocess.Popen(
        [sys.executable, "-m", "vgcbot.play", "--ckpt", str(ckpt), "--port", str(port), "--n", "1", "--name", "testbot"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        lines = []
        deadline = time.time() + 120
        while not any("waiting for challenges from anyone" in line for line in lines):
            assert time.time() < deadline and bot.poll() is None, "".join(lines)
            lines.append(bot.stdout.readline())
        out = "".join(lines)
        assert f"http://localhost:{port}" in out and "Find a user" in out

        person = Person(
            account_configuration=AccountConfiguration("someone", None),
            server_configuration=local_server(port),
            battle_format="gen9championsvgc2026regmd",
            team=PoolTeambuilder(load_pool()[-5:]),
            accept_open_team_sheet=True,
        )
        asyncio.run(asyncio.wait_for(person.send_challenges("testbot", 1), 300))
        assert person.n_finished_battles == 1
        said = [c for c in person.chat if c.startswith("Win chance")]
        assert said and "team preview" in said[0] and "testbot" in said[0] and "someone" in said[0], person.chat
        rest, _ = bot.communicate(timeout=120)
        assert "done:" in rest and "/1 won" in rest, rest
    finally:
        if bot.poll() is None:
            bot.terminate()
            bot.wait(timeout=30)
