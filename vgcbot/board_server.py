"""The web page of the analysis board (vgcbot.board), on this machine only.

    python -m vgcbot.board --ckpt runs/.../latest.pt     # http://localhost:8100
"""

from __future__ import annotations

import argparse
import json
import threading
import socket
import secrets
import ipaddress
import random
import re
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .board import Analyst, BoardError, Gone, old_evs, pack, packed
from .vocab import default_vocab, to_id
from .teams import load_pool

PAGE = Path(__file__).with_name("board.html")
MAX_BODY = 200_000


def team_info(packed: str) -> dict:
    stones = default_vocab().mega_stones
    mons = []
    for m in packed.split("]"):
        f = m.split("|")
        mons.append({"name": f[1] or f[0], "item": f[2], "ability": f[3], "moves": f[4].split(","), "mega": to_id(f[2]) in stones})
    return {"packed": packed, "mons": mons}


# a link to a shared team -> where its text is; only these sites are ever fetched
SITE = r"(?:https?://)?(?:www\.)?"
LINKS = (
    (SITE + r"pokepast\.es/([0-9a-f]{8,32})(?:/(?:raw|json)?)?/?", "https://pokepast.es/{}/raw"),
    (SITE + r"pastebin\.com/(?:raw/)?([0-9a-z]{6,12})/?", "https://pastebin.com/raw/{}"),
    # Showdown's Share button, with the password of a private team
    (r"(?:<<view-team-|" + SITE + r"(?:psim\.us/(?:t/|view-team-)|play\.pokemonshowdown\.com/(?:t/|view-team-)|teams\.pokemonshowdown\.com/view/))"
     r"(\d+)(?:-([0-9a-z]+))?/?(?:>>)?", "https://teams.pokemonshowdown.com/api/getteam?teamid={}&password={}"),
)


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read(MAX_BODY).decode("utf-8", "replace")


def team_text(text: str) -> str:
    """The team in the box: as pasted, or behind a PokePaste, Pastebin or Showdown link."""
    text = text.strip()
    for link, raw in LINKS:
        m = re.fullmatch(link, text, re.I)
        if not m:
            continue
        try:
            out = fetch(raw.format(*(x or "" for x in m.groups())))
        except urllib.error.HTTPError as e:
            raise BoardError("There is no team at this link." if e.code == 404
                             else f"The site refused this link ({e.code}). Copy the team's text instead.") from e
        except OSError as e:
            raise BoardError("I can't reach that site right now. Copy the team's text instead.") from e
        if "getteam" not in raw:
            return out
        try:  # "]" and then JSON
            team = json.loads(out.lstrip("]")).get("team")
        except (ValueError, AttributeError):
            team = None
        if not team:
            raise BoardError("Showdown does not show me this team: it is gone, or private (then use the link with its password).")
        return team
    if re.match(r"(https?://|www\.)\S+$", text):
        raise BoardError("I can only open links from Showdown, pokepast.es and pastebin.com. Copy the team's text instead.")
    return text


def home_address() -> str | None:
    """This computer's address on the home network (nothing is sent), or None."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            ip = ipaddress.ip_address(s.getsockname()[0])
        except OSError:
            return None
    return str(ip) if ip.is_private and not ip.is_loopback and not ip.is_link_local else None


def home_code(path: Path) -> str:
    """The code in the link for other devices, made once and kept in `path`."""
    if path.exists() and len(code := path.read_text().strip()) >= 16:
        return code
    code = secrets.token_urlsafe(12)
    path.write_text(code)
    return code


def handler(analyst: Analyst, pool: list[str], port: int, home: str | None = None, code: str = ""):
    """home: the address other devices use; they need `code`, which the link http://home:port/code gives them."""
    if home and not code:
        raise ValueError("other devices need a code")
    hosts = {f"{home}:{port}"} if home else {f"localhost:{port}", f"127.0.0.1:{port}"}

    def same(given: str) -> bool:
        return secrets.compare_digest(given.encode("utf-8", "replace"), code.encode())

    class Handler(BaseHTTPRequestHandler):
        timeout = 30  # a connection that says nothing is dropped

        def log_message(self, *_):
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, d: dict) -> None:
            self._send(code, json.dumps(d).encode(), "application/json")

        def _ours(self) -> bool:  # not another website talking to this port through the browser
            if self.headers.get("Host") not in hosts:
                self._json(403, {"error": "Open this page as localhost."})
                return False
            if home:
                given = [x.strip()[6:] for x in (self.headers.get("Cookie") or "").split(";") if x.strip().startswith("board=")]
                if not any(same(x) for x in given):
                    self._json(403, {"error": "Open the board with its full link, including the code at the end."})
                    return False
            return True

        def do_GET(self):
            if home and self.headers.get("Host") in hosts and same(self.path.strip("/")):
                self.send_response(303)
                self.send_header("Location", "/")
                self.send_header("Set-Cookie", f"board={code}; Path=/; HttpOnly; SameSite=Lax; Max-Age=31536000")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if not self._ours():
                return
            if self.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/sample":
                self._json(200, team_info(pack(random.choice(pool))))
            else:
                self._json(404, {"error": "There is nothing here."})

        def do_POST(self):
            if not self._ours():
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_BODY or self.headers.get("Content-Type") != "application/json":
                    raise BoardError("I can't read this request.")
                try:
                    d = json.loads(self.rfile.read(n))
                except ValueError as e:
                    raise BoardError("I can't read this request.") from e
                if not isinstance(d, dict):
                    raise BoardError("I can't read this request.")
                if self.path == "/api/team":
                    text = team_text(str(d.get("text") or ""))
                    out = team_info(pack(text))
                    if old_evs(packed(text)):
                        out["note"] = "This team was written with old EVs; I turned them into Champions stat points (252 is 32)."
                    elif not any(m.split("|")[6].strip(",") for m in packed(text).split("]")):
                        out["note"] = "This team has no stat points, so played-out turns count it as having none."
                    self._json(200, out)
                elif self.path == "/api/options":
                    self._json(200, analyst.options(d))
                elif self.path == "/api/play":
                    self._json(200, analyst.play(d))
                elif self.path == "/api/analyse":
                    t = time.perf_counter()
                    out = analyst.analyse(d)
                    self._json(200, {**out, "seconds": round(time.perf_counter() - t, 1)})
                else:
                    self._json(404, {"error": "There is nothing here."})
            except BoardError as e:
                self._json(410 if isinstance(e, Gone) else 400, {"error": str(e)})
            except Exception as e:  # a bug: say so, and keep the server up
                traceback.print_exc()
                self._json(500, {"error": f"Something went wrong here ({type(e).__name__}: {e})."})

    return Handler


def serve(analyst: Analyst, pool: list[str], port: int, home: str | None = None, code: str = "") -> ThreadingHTTPServer:
    return ThreadingHTTPServer((home or "127.0.0.1", port), handler(analyst, pool, port, home, code))


def main(argv=None) -> None:
    from .arena import pick_device
    from .model import load_checkpoint
    from .play import DEFAULT_CKPT, ROOT

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="the network (default: checkpoints/base.pt)")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--teams", default=str(ROOT / "data" / "teams_tournament.packed"), help="the teams the page can fill in")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--home", action="store_true", help="also open it to your home network, for your phone; the link has a secret code")
    ap.add_argument("--code-file", default=str(ROOT / "board.code"), help="where that code is kept")
    args = ap.parse_args(argv)
    model, _ = load_checkpoint(args.ckpt, pick_device(args.device))
    model.eval()
    analyst, pool = Analyst(model), load_pool(args.teams)
    server = serve(analyst, pool, args.port)
    print(f"The analysis board is at http://localhost:{args.port}  (Ctrl+C stops it)", flush=True)
    if args.home:
        ip = home_address()
        if ip is None:
            print("I found no home network, so other devices can't open it.", flush=True)
        else:
            code = home_code(Path(args.code_file))
            threading.Thread(target=serve(analyst, pool, args.port, ip, code).serve_forever, daemon=True).start()
            print(f"On your phone, on the same Wi-Fi: http://{ip}:{args.port}/{code}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
