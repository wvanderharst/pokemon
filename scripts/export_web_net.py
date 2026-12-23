"""Writes a network and the tables of its inputs as one file for the web board (rust/vgcbot_net.rs).

    python scripts/export_web_net.py runs/x/latest.pt web/board/net.b64.txt

Weights become 8-bit numbers with a scale per row (--float: 32-bit, to compare). A name ending
in .txt gets the file as base64, which a web page can load as text.
"""

from __future__ import annotations

import argparse
import base64
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OBS_ARGS = """species_vocab species_base species_key species_mega item_vocab item_stone ability_vocab move_vocab move_head
move_tail move_type move_status move_maxpp move_target type_map eff single_turn fx_turn move_stall curse pollen_puff
quark_drive infestation move_extra""".split()


def entry(name: str, x, quantize: bool = False) -> bytes:
    """One named array (vgcbot_net.rs: File)."""
    if isinstance(x, str):
        data, kind, dims = x.encode(), b"t", (len(x.encode()),)
    else:
        a = np.atleast_1d(np.asarray(x))
        dims = a.shape
        if a.dtype.kind == "f" and quantize:
            rows = a.reshape(len(a), -1).astype(np.float32)
            scale = np.maximum(np.abs(rows).max(1), 1e-12).astype(np.float32) / 127
            q = np.clip(np.rint(rows / scale[:, None]), -127, 127).astype(np.int8)
            data, kind = scale.astype("<f4").tobytes() + q.tobytes(), b"q"
        elif a.dtype.kind == "f":
            data, kind = a.astype("<f4").tobytes(), b"f"
        else:
            data, kind = a.astype("<i4").tobytes(), b"i"
    n = name.encode()
    return bytes([len(n)]) + n + kind + bytes([len(dims)]) + struct.pack(f"<{len(dims)}I", *dims) + data


def captured(module, name: str, build) -> tuple:
    """The arguments `build` hands to the engine's class `name`."""
    got = []
    real = getattr(module, name)
    setattr(module, name, lambda *a: got.append(a))
    try:
        build()
    finally:
        setattr(module, name, real)
    return got[0]


def blob(checkpoint: str, quantize: bool = True) -> bytes:
    from pikapro import _pikapro

    from vgcbot import belief, fast
    from vgcbot.model import load_checkpoint

    model, _ = load_checkpoint(checkpoint)
    if not model.cfg.smolgen:
        raise SystemExit("the web board's network has the smolgen module; this one does not")
    out = [entry("net", np.array([model.cfg.d_model, model.cfg.n_layers, model.cfg.n_heads]))]
    for k, v in model.state_dict().items():
        if not k.startswith(("opp_move_head", "opp_switch_head")):  # only trained with
            out.append(entry(k, v.numpy(), quantize and v.dim() == 2 and v.numel() > 4096))
    for k in ("mega_stone", "mega_species", "mega_ability", "mega_f"):
        out.append(entry(k, getattr(model, k).numpy()))
    make = getattr(fast.tables, "__wrapped__", fast.tables)
    out += [entry(k, v) for k, v in zip(OBS_ARGS, captured(_pikapro, "VgcTables", make), strict=True)]
    make = getattr(belief.fast_tables, "__wrapped__", belief.fast_tables)
    text = lambda x: ("1" if x else "0") if isinstance(x, bool) else ",".join(map(str, x)) if isinstance(x, list) else "" if x is None else str(x)  # noqa: E731
    for k, v in captured(_pikapro, "VgcBeliefTables", make)[0].items():
        if k == "chart":
            v = np.array(v, np.float32)
        elif isinstance(v, list):
            v = "\n".join("\t".join(map(text, r)) if isinstance(r, tuple) else r for r in v)
        out.append(entry(k, v if isinstance(v, (str, np.ndarray)) else np.array([int(v)])))
    return b"VGC1" + struct.pack("<I", len(out)) + b"".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--float", action="store_true", help="32-bit weights")
    a = p.parse_args()
    b = blob(a.checkpoint, not a.float)
    Path(a.out).write_bytes(base64.b64encode(b) if a.out.endswith(".txt") else b)
    print(f"{a.out}: {Path(a.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
