#!/usr/bin/env python3
"""Neutralize Ascend-NPU-only side effects in a torchtitan-npu checkout for CUDA.

Usage: python3 scripts/patch_v41_cuda_runtime.py /work/torchtitan-npu

The DeepSeek-V4.1 *model* code (torchtitan_npu.models.deepseek_v4_1) is pure
PyTorch and runs on CUDA once these import-time NPU hooks are removed:
  - package root must not import NPU patches/ops/extensions (torch_npu/CANN)
  - patches root must not eagerly import torch_npu patches
  - device probes must answer False without importing torch_npu
  - model package __init__ must not import the NPU checkpoint adapters
The recipe explicitly imports the pure-PyTorch TorchTitan 0.4.0 backports
(rope split, LimitedSwiGLU/pre-W2 score absorption, token dispatcher, mHC).
"""
from __future__ import annotations

import pathlib
import sys


def patch(root_dir: pathlib.Path) -> None:
    root = root_dir / "torchtitan_npu"
    if not root.is_dir():
        raise SystemExit(f"torchtitan_npu package not found under {root_dir}")
    (root / "__init__.py").write_text("# CUDA shim: NPU package side effects disabled.\n")
    (root / "patches/__init__.py").write_text(
        "# CUDA shim: pure-torch patches are imported explicitly by the recipe.\n"
    )
    (root / "patches/torch_npu/__init__.py").write_text(
        "# CUDA shim: no torch_npu patches.\n"
    )
    (root / "patches/torch_npu/device.py").write_text(
        "def is_a5():\n"
        "    return False\n\n"
        "def is_ascend910():\n"
        "    return False\n"
    )
    (root / "ops/__init__.py").write_text("# CUDA shim: no NPU ops.\n")
    for rel in (
        "models/deepseek_v4_1/__init__.py",
        "models/deepseek_v4/__init__.py",
    ):
        p = root / rel
        if not p.exists():
            continue
        lines = [
            line
            for line in p.read_text().splitlines()
            if "state_dict_adapter" not in line
        ]
        p.write_text("\n".join(lines) + "\n")
    # Use Attention Gym's fused Triton gather_attn on CUDA when available.
    att = root / "models/deepseek_v4_1/attention.py"
    if att.exists():
        text = att.read_text()
        old = '            impl="reference",'
        new = (
            '            impl=(__import__("os").environ.get("V41_ATTN_IMPL") '
            'or ("fused" if q.device.type == "cuda" else "reference")),'
        )
        if old in text:
            att.write_text(text.replace(old, new, 1))
    print(f"patched CUDA shim: {root}")


if __name__ == "__main__":
    target = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/work/torchtitan-npu")
    patch(target)
