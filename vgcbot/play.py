"""Run a trained bot on a server.

Play against it in your browser: this starts a Showdown server on this
machine, puts the bot on it and prints what to open (http://localhost:8000).
With no --ckpt it plays the newest trained bot, checkpoints/base.pt:
    python -m vgcbot.play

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
from .servers import SHOWDOWN, VGCBOT, default_showdown_dir, local_server, start_local_servers, stop_servers
from .teams import PoolTeambuilder, load_pool

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = ROOT / "checkpoints" / "base.pt"  # the newest trained bot (README, results)
FOREVER = 10**9


def browser_help(args) -> str:
    return f"""
Play against {args.name} in your browser:
  1. Open http://localhost:{args.port}  It moves on to https://localhost{"" if args.port == 8000 else f"--{args.port}"}.psim.us,
     Showdown's own client, connected to the server on this machine. From another computer,
     use this machine's address instead of localhost.
  2. Click "Choose name" and pick any name (no password on this server).
  3. Teambuilder > New Team > format "[Gen 9 Champions] VGC 2026 Reg M-D" > Import from text,
     and paste a team, e.g. one from {ROOT / "data" / "teams_regmd.txt"}
  4. Home > "Find a user" > {args.name} > Challenge, same format, your team.
     Accept the open team sheets when asked: the bot was trained with them.
The bot brings a random team from its pool each battle. Ctrl+C here stops it.
"""


def read_team(path: str | None) -> str | None:
    if not path:
        return None
    return Path(path).read_text(encoding="utf-8").strip()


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
        search = None
        if args.search:
            from .live_search import LiveSearch

            opts = {}
            if args.search_style == "secure":
                from .counted import Secure

                opts = dict(secure=Secure())
            elif args.search_style != "average":
                from .counted import Robust

                opts = dict(candidates=6, opponent_options=6,
                            robust=Robust(reply="prior" if args.search_style == "robust-prior" else "regret"))
            if args.search_punish:
                from .counted import Punish

                opts["punish"] = Punish(seconds=args.search_punish)
            if args.search_preview:
                opts["preview"] = {}  # vgcbot.preview_search's defaults
            search = LiveSearch(batcher.model, depth=args.search_depth, **opts)
        return NeuralPlayer(batcher, account_configuration=account, server_configuration=local_server(args.port),
                            say_win_chance=not args.quiet, search=search, **common)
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
    who = args.accept_from or "anyone"
    print(f"{bot.username} is waiting for challenges from {who} in {args.format}", flush=True)
    await bot.accept_challenges(args.accept_from, args.n)
    print(f"done: {bot.n_won_battles}/{bot.n_finished_battles} won", flush=True)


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
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="the bot to play (default: checkpoints/base.pt, the newest)")
    ap.add_argument("--server", choices=["local", "showdown", "vgcbot"], default="local",
                    help="local: a Showdown server on this machine, started if needed, to play in your browser")
    ap.add_argument("--port", type=int, default=8000, help="local server port")
    ap.add_argument("--showdown-dir", default=default_showdown_dir(), help="local: where Showdown is installed")
    ap.add_argument("--name", default="vgcbot", help="the bot's username on a local server")
    ap.add_argument("--format", default=DEFAULT_FORMAT)
    ap.add_argument("--team", default=None, help="team file (Showdown export or packed)")
    ap.add_argument("--teams", default=None, help="team pool to draw from when --team is not given")
    ap.add_argument("--arena-teams", action="store_true", help="the server hands out teams (random-team ladders)")
    ap.add_argument("--accept-from", default=None, help="accept challenges only from this user (local: anyone by default)")
    ap.add_argument("--n", type=int, default=None, help="challenges to accept (default: no limit locally, 10 elsewhere)")
    ap.add_argument("--concurrent", type=int, default=1)
    ap.add_argument("--quiet", action="store_true",
                    help="local: do not post the win chances (the bot's and yours) and, with --search, what it "
                         "considered (after each turn) in the battle chat")
    ap.add_argument("--accept-ots", action=argparse.BooleanOptionalAction, default=None,
                    help="accept open team sheets (default: on for a local server)")
    ap.add_argument("--search", action="store_true",
                    help="local: search every turn (vgcbot.counted) in a copy of the battle; a few seconds a turn")
    ap.add_argument("--search-depth", type=int, default=1, help="with --search: turns to look ahead (1 or 2)")
    ap.add_argument("--search-style", choices=["average", "robust", "robust-prior", "secure"], default="average",
                    help="with --search: score a move by its average against the likely replies, or also by its worst "
                         "plausible one (counted.Robust), with the reply mix solved (robust) or guessed (robust-prior); secure: the "
                         "mix that holds best against an opponent who knows it (vgcbot.secure)")
    ap.add_argument("--search-punish", type=float, default=0, metavar="SECONDS",
                    help="with --search-style robust: also try every legal reply to its best moves, for at most about "
                         "this long a turn, and avoid moves that a reply it did not expect punishes (vgcbot.punish)")
    ap.add_argument("--search-preview", action="store_true",
                    help="with --search: also search which four to bring and lead with (vgcbot.preview_search)")
    ap.add_argument("--belief-model", default=None, help="with --search: a belief model (vgcbot.belief_model) for its guesses")
    ap.add_argument("--sample", action="store_true", help="sample instead of playing the most likely action")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log-level", type=int, default=25)
    args = ap.parse_args(argv)
    local = args.server == "local"
    if args.accept_ots is None:
        args.accept_ots = local
    if args.n is None:
        args.n = FOREVER if local else 10
    if not Path(args.ckpt).exists():
        ap.error(f"no checkpoint at {args.ckpt}: train one (scripts/train_small.sh) or pass --ckpt")

    model, _ = load_checkpoint(args.ckpt, pick_device(args.device))
    batcher = InferenceBatcher(model, greedy=not args.sample, max_wait_ms=1.0)
    if args.search and not local:
        ap.error("--search needs the local server (it reads the battle's input log from it)")
    if args.belief_model:
        from .belief_model import BeliefSampler, load_belief, set_belief_model

        set_belief_model(BeliefSampler(load_belief(args.belief_model, "cpu")))
    if args.server == "vgcbot":
        asyncio.run(arena_loop(args, batcher))
        return
    if not local and not args.accept_from:
        ap.error("--accept-from is required on the public Showdown server")
    procs = []
    if local:
        if not (Path(args.showdown_dir) / "pokemon-showdown").exists():
            ap.error(f"Showdown is not installed at {args.showdown_dir}: run setup.sh, or pass --showdown-dir")
        procs = start_local_servers(args.showdown_dir, [args.port])  # leaves a running server alone
        print(browser_help(args), flush=True)
    try:
        asyncio.run(accept_loop(args, batcher))
    except KeyboardInterrupt:
        pass
    finally:
        stop_servers(procs)


if __name__ == "__main__":
    main()
