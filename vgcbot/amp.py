"""Mixed precision: bf16 autocast on a GPU, and on the CPU when asked.

VGCBOT_AMP (environment variable, read on each call so worker processes see it):
    auto (default)  bf16 on a GPU that has it natively (NVIDIA Ampere or newer:
                    A100, H100, L4, RTX 30xx/40xx); fp32 elsewhere, e.g. on a
                    T4 (Colab's and Kaggle's free GPU), where bf16 is emulated
    bf16            bf16 on any device; on the CPU this rehearses a GPU run's
                    numerics without a GPU (slower than fp32 there)
    off             fp32 everywhere

The model's heads cast to float before softmax and losses (see model.py), so
only the encoder and head matmuls run in bf16.
"""

from __future__ import annotations

import contextlib
import functools
import os

import torch

MODES = ("auto", "bf16", "off")


def mode() -> str:
    m = os.environ.get("VGCBOT_AMP", "auto").strip().lower() or "auto"
    if m not in MODES:
        raise ValueError(f"VGCBOT_AMP must be one of {MODES}, not {m!r}")
    return m


@functools.cache
def cuda_bf16() -> bool:
    """True when the GPU does bf16 in hardware."""
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)


def enabled(device: torch.device | str) -> bool:
    device = torch.device(device)
    m = mode()
    if m == "off":
        return False
    if m == "bf16":
        return device.type in ("cuda", "cpu")
    return device.type == "cuda" and cuda_bf16()


def autocast(device: torch.device | str):
    """bf16 autocast for `device` if enabled, else a no-op context."""
    device = torch.device(device)
    if enabled(device):
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()
