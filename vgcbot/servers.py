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
import shutil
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


CHAT_MARK = "// vgcbot: lets a player post in its own battle"
CHAT_COMMAND = CHAT_MARK + """ on this local server, where guests cannot
// chat in battles. vgcbot.play's bot posts both players' win chances with it.
exports.commands = Object.assign(exports.commands || {}, {
	vgcbotsay(target, room, user) {
		if (!room || !room.battle || !room.battle.playerTable[user.id]) return;
		room.add(`|c|${user.getIdentity(room)}|${target.slice(0, 300)}`).update();
	},
});
"""


STATE_MARK = "// vgcbot: lets a local player save its battle's input log"
STATE_COMMAND = STATE_MARK + """ (teams, seed and choices so far) to a
// file, for vgcbot.live_search to rebuild the battle in its engine. Only for a player of
// the battle connected from this machine; leaves no trace in the battle log.
exports.commands = Object.assign(exports.commands || {}, {
	vgcbotinputlog(target, room, user, connection) {
		if (!room || !room.battle || !room.battle.playerTable[user.id]) return;
		const ip = String(connection.ip || '');
		if (!['127.0.0.1', '::1', '::ffff:127.0.0.1'].includes(ip)) return;
		const file = JSON.stringify(String(target));
		void room.battle.stream.write('>eval (battle.log.pop(), battle.inputLog.pop(), ' +
			'require("fs").writeFileSync(' + file + ', battle.inputLog.join("\\\\n")), new Promise(() => {}))');
	},
});
"""


def ensure_local_config(showdown_dir: str | Path) -> None:
    """Adds the /vgcbotsay and /vgcbotinputlog commands to the local server's config/config.js (once)."""
    cfg = Path(showdown_dir) / "config" / "config.js"
    if not cfg.exists():
        example = cfg.with_name("config-example.js")
        if not example.exists():
            return
        shutil.copy(example, cfg)
    text = cfg.read_text(encoding="utf-8")
    for mark, command in ((CHAT_MARK, CHAT_COMMAND), (STATE_MARK, STATE_COMMAND)):
        if mark not in text:
            text = text.rstrip("\n") + "\n\n" + command
    cfg.write_text(text, encoding="utf-8")


def start_local_servers(showdown_dir: str | Path, ports: list[int], log_dir: str | Path | None = None) -> list[subprocess.Popen]:
    """Starts a Showdown server on every port that is not already serving."""
    showdown_dir = Path(showdown_dir)
    procs = []
    if any(not _port_open(port) for port in ports):
        ensure_local_config(showdown_dir)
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
