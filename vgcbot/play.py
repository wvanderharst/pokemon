"""Run a trained bot on a server.

Practice on your own machine (start a local server, then challenge the bot
from the Showdown client pointed at it, or from another script):
    python -m vgcbot.play --ckpt runs/ppo/latest.pt --server local --accept-from yourname

Accept challenges on the public Showdown server, from one user, with a
registered bot account (PS_USERNAME / PS_PASSWORD in the environment):
    python -m vgcbot.play --ckpt runs/ppo/latest.pt --server showdown --accept-from yourname

Play rated games on vgc.bot, the ladder for VGC bots (register the bot at
https://vgc.bot/account; ARENA_BOT_NAME / ARENA_BOT_TOKEN in the environment):
    python -m vgcbot.play --ckpt runs/ppo/latest.pt --server vgcbot \\
        --format gen9championsvgc2026regmdots --team my_team.txt

Public Showdown only matches bot accounts against players who opted in with
/allowbots, and letting a bot play rated games on a normal account breaks its
rules: do not do that. Credentials are only read from the environment.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from poke_env.ps_client import AccountConfiguration

from .arena import DEFAULT_FORMAT, pick_device
from .batcher import InferenceBatcher
from .model import load_checkpoint
from .player import NeuralPlayer
from .servers import SHOWDOWN, VGCBOT, local_server
from .teams import PoolTeambuilder, load_pool


def read_team(path: str | None) -> str | None:
    if not path:
        return None
    return Path(path).read_text().strip()


def make_bot(args, batcher: InferenceBatcher) -> NeuralPlayer:
    team = read_team(args.team)
    if team is None and not args.arena_teams:
        team = PoolTeambuilder(load_pool(args.teams))
    common = dict(
        battle_format=args.format,
        team=team,
        max_concurrent_battles=args.concurrent,
        accept_open_team_sheet=args.accept_ots,
        log_level=args.log_level,
    )
    if args.server == "local":
        account = AccountConfiguration(args.name, None)
        return NeuralPlayer(batcher, account_configuration=account, server_configuration=local_server(args.port), **common)
    if args.server == "showdown":
        account = AccountConfiguration(os.environ["PS_USERNAME"], os.environ["PS_PASSWORD"])
        return NeuralPlayer(batcher, account_configuration=account, server_configuration=SHOWDOWN, **common)
    if args.server == "vgcbot":
        account = AccountConfiguration(os.environ["ARENA_BOT_NAME"], os.environ["ARENA_BOT_TOKEN"])
        common["accept_open_team_sheet"] = False  # team sheets follow the ladder there
        return NeuralPlayer(batcher, account_configuration=account, server_configuration=VGCBOT, **common)
    raise ValueError(args.server)


async def accept_loop(args, batcher: InferenceBatcher) -> None:
    bot = make_bot(args, batcher)
    print(f"{bot.username} is waiting for challenges from {args.accept_from} in {args.format}")
    await bot.accept_challenges(args.accept_from, args.n)
    print(f"done: {bot.n_won_battles}/{bot.n_finished_battles} won")


async def arena_loop(args, batcher: InferenceBatcher) -> None:
    """vgc.bot pairs battles itself: log in, send the team, play what comes, reconnect."""
    while True:
        bot = make_bot(args, batcher)
        client = bot.ps_client

        async def send_team():
            await client.logged_in.wait()
            await client.set_team(bot.next_team)

        sending = asyncio.run_coroutine_threadsafe(send_team(), client.loop)
        await asyncio.wrap_future(client._listening_coroutine)
        sending.cancel()
        ws = getattr(client, "websocket", None)
        if ws is not None and getattr(ws, "close_code", None) == 4001:
            print("another process logged in as this bot; exiting")
            return
        await asyncio.sleep(5)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--server", choices=["local", "showdown", "vgcbot"], default="local")
    ap.add_argument("--port", type=int, default=8000, help="local server port")
    ap.add_argument("--name", default="vgcbot", help="the bot's username on a local server")
    ap.add_argument("--format", default=DEFAULT_FORMAT)
    ap.add_argument("--team", default=None, help="team file (Showdown export or packed)")
    ap.add_argument("--teams", default=None, help="team pool to draw from when --team is not given")
    ap.add_argument("--arena-teams", action="store_true", help="the server hands out teams (random-team ladders)")
    ap.add_argument("--accept-from", default=None, help="accept challenges from this user")
    ap.add_argument("--n", type=int, default=10, help="challenges to accept")
    ap.add_argument("--concurrent", type=int, default=1)
    ap.add_argument("--accept-ots", action="store_true", help="accept open team sheets")
    ap.add_argument("--sample", action="store_true", help="sample instead of playing the most likely action")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log-level", type=int, default=25)
    args = ap.parse_args(argv)

    model, _ = load_checkpoint(args.ckpt, pick_device(args.device))
    batcher = InferenceBatcher(model, greedy=not args.sample, max_wait_ms=1.0)
    if args.server == "vgcbot":
        asyncio.run(arena_loop(args, batcher))
    else:
        if not args.accept_from:
            ap.error("--accept-from is required for local and showdown")
        asyncio.run(accept_loop(args, batcher))


if __name__ == "__main__":
    main()
