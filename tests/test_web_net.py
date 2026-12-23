"""The web board's network (rust/vgcbot_net.rs, compiled to WebAssembly) against PyTorch's."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pikapro = pytest.importorskip("pikapro")
from vgcbot import fast  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.model import ModelConfig, build_model, load_checkpoint, save_checkpoint  # noqa: E402
from vgcbot.preview_search import expand_previews  # noqa: E402
from vgcbot.search import expand  # noqa: E402
from vgcbot.sim import ROLES, _Match, engine_belief, fast_obs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
WASM = ROOT / "web" / "board" / "engine.wasm.txt"
pytestmark = pytest.mark.skipif(not (shutil.which("node") and WASM.exists() and fast.available()), reason="needs node and the Rust engine")


def battles(model, n: int, turns: int, seed: int = 0):
    """Battles played with the network's likelier choices: what node replays, and PyTorch's answers."""
    from vgcbot.counted import rust_search

    rng = np.random.default_rng(seed)
    pool = [t["team"] for t in json.loads((ROOT / "web" / "board" / "teams.json").read_text())]
    batcher = InferenceBatcher(model, greedy=True)
    games, want = [], []
    for g in range(n):
        teams = [pool[int(i)] for i in rng.choice(len(pool), 2, replace=False)]
        b = pikapro.Battle(fast.FORMAT, teams, seed=g, players=list(ROLES))
        m = object.__new__(_Match)
        m.b, m.teams, m.trackers = b, teams, {}
        steps = []
        for _ in range(3 * turns):
            if b.over or b.turn > turns:
                break
            todo = []
            for s in (0, 1):
                kind = b.request_kind(s)
                if kind == "wait":
                    continue
                obs = fast_obs(m, s)
                if kind == "team_preview":
                    steps.append(["lineups", s])
                    (picks, p), = expand_previews(batcher, [fast.strip(obs)], 8)
                    want.append(("lineups", list(zip(map(tuple, picks), p)), batcher.value_batch([fast.strip(obs)])[0]))
                    todo.append((s, fast.preview_choice(picks[int(rng.integers(len(picks)))])))
                    continue
                (cands, p, v), = expand(batcher, [fast.strip(obs)], 12, absolute=True)
                steps.append(["think", s])
                want.append(("think", [(tuple(c), float(x)) for c, x in zip(cands, p)], v))
                todo.append((s, fast.choice(obs, *cands[int(rng.integers(min(4, len(cands))))])))
            if b.turn and all(b.request_kind(s) == "move" for s in (0, 1)) and b.turn % 2:
                ours, theirs = ([fast.choice(fast_obs(m, s), *c) for c in expand(batcher, [fast.strip(fast_obs(m, s))], 3)[0][0]] for s in (0, 1))
                for how in ("scan", "count"):
                    steps.append(["cells", 0, ";".join(ours), ";".join(theirs), how, 5])
                    s = rust_search(batcher, lambda s: s.add(b, engine_belief(m, 0).inner, engine_belief(m, 1).inner, 0, ours, theirs, [5],
                                                             count=how == "count", average=how == "scan"), 1)
                    batch = s.values(both=True)
                    v = iter(np.array(batcher.run_arrays("value", batch) if batch is not None else []).reshape(-1, 2))
                    tot, w = np.zeros((2, len(ours) * len(theirs)))
                    for _, c, o, p, r in s.leaves():
                        if r is None:
                            x, y = next(v)
                            r = (x + 1 - y) / 2
                        if r >= 0:
                            tot[c * len(theirs) + o] += p * r
                            w[c * len(theirs) + o] += p
                    want.append(("cells", (tot / w).tolist(), None))
            for s, text in todo:
                steps.append(["submit", s, text])
                b.submit(s, text)
        games.append({"teams": teams, "seed": g, "steps": steps})
    return games, want


def compare(checkpoint: str, tmp: Path, quantize: bool, n: int, turns: int) -> dict:
    """The largest differences, per kind of answer."""
    from export_web_net import blob

    torch.set_num_threads(1)
    (tmp / "net.bin").write_bytes(blob(checkpoint, quantize))
    games, want = battles(load_checkpoint(checkpoint)[0].eval(), n, turns)
    (tmp / "games.json").write_text(json.dumps(games))
    r = subprocess.run(["node", str(ROOT / "web" / "check.js"), str(tmp / "net.bin"), str(tmp / "games.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout)
    assert len(got["out"]) == len(want)
    off = {k: [] for k in ("value", "chance", "lineup", "scan and count")}
    top = []
    for (kind, x, v), g in zip(want, got["out"]):
        if kind == "cells":
            off["scan and count"] += [abs(a - b) for a, b in zip(x, g)]
            continue
        off["value"].append(abs(v - g["win"]))
        if kind == "think":
            mine = {}
            for o in g["moves"]:
                mine[tuple(o["acts"])] = o["chance"]
                assert len(o["slots"]) == 2, f"the engine refuses {o['text']}"
            off["chance"] += [abs(p - mine[t]) for t, p in x]
            top.append(tuple(g["moves"][0]["acts"]) == x[0][0])
        else:
            mine = {(frozenset(o["four"][:2]), frozenset(o["four"][2:])): o["chance"] for o in g["list"]}
            off["lineup"] += [abs(p - mine[frozenset(t[:2]), frozenset(t[2:])]) for t, p in x]
    return {**{k: (float(np.mean(v)), float(np.max(v))) for k, v in off.items()}, "same top choice": float(np.mean(top)),
            "answers": len(want), "ms": got["ms"]}


def test_same_as_pytorch(tmp_path):
    torch.manual_seed(3)
    model = build_model(ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=96, smolgen=32))
    with torch.no_grad():  # the parts that start at zero
        for k, p in model.named_parameters():
            if not p.any():
                p.normal_(0, 0.1)
    save_checkpoint(tmp_path / "x.pt", model)
    r = compare(str(tmp_path / "x.pt"), tmp_path, False, 4, 6)
    assert max(r[k][1] for k in ("value", "chance", "lineup", "scan and count")) < 1e-4, r
