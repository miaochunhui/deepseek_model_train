#!/usr/bin/env python3
"""Make full-block (`BLOCK_COMPILE=1`) compilation work for DeepSeek-V4.1 on CUDA.

Usage: python3 scripts/patch_v41_block_compile.py /work/torchtitan-npu-bc

Applied AFTER scripts/patch_v41_cuda_runtime.py.  The CUDA shim already
forces EP=1 blocks to `fullgraph=True`.  Remaining blockers fixed here:

* attn-gym's `gather_attn(impl="fused")` uses a custom `autograd.Function`.
  Under `fullgraph=True` Dynamo rejects it when the same Tensor object is
  passed to two forward arguments ("autograd.Function.apply: duplicate tensor
  input").  For compress_ratio <= 1 the metadata makes
  `cu_seqlens_k is cu_seqlens`; always pass a fresh view of `cu_seq_k` so the
  two arguments are distinct tensor objects while keeping identical
  values/storage and no Python identity branch for Dynamo to guard on.
* the CUDA shim's inline `impl=(__import__("os").environ.get(...))` is a
  Dynamo-skipped call under `fullgraph=True`; resolve the env override once at
  module import and use the resulting constant string in `forward`.
"""
from __future__ import annotations

import pathlib
import sys


def _patch_attention(root: pathlib.Path) -> None:
    att = root / "models/deepseek_v4_1/attention.py"
    if not att.exists():
        raise SystemExit(f"attention.py not found under {root}")
    text = att.read_text()

    old = "        cu_seqlens_k = attention_metadata.cu_seq_k\n"
    new = (
        "        # block_compile patch: Dynamo's autograd.Function tracing rejects\n"
        "        # the same tensor object in two inputs; ratio<=1 aliases cu_seq_q.\n"
        "        cu_seqlens_k = attention_metadata.cu_seq_k.view(-1)\n"
    )
    if new not in text:
        if old not in text:
            raise SystemExit("attention.py anchor for cu_seqlens_k not found")
        text = text.replace(old, new, 1)

    old_impl = (
        '            impl=(__import__("os").environ.get("V41_ATTN_IMPL") '
        'or ("fused" if q.device.type == "cuda" else "reference")),\n'
    )
    new_impl = (
        '            impl=_V41_ATTN_IMPL or '
        '("fused" if q.device.type == "cuda" else "reference"),\n'
    )
    if old_impl in text:
        text = text.replace(old_impl, new_impl, 1)
        marker = "from dataclasses import dataclass\n"
        decl = (
            "import os as _os\n"
            "\n"
            '_V41_ATTN_IMPL = _os.environ.get("V41_ATTN_IMPL")\n'
            "\n"
        )
        if "_V41_ATTN_IMPL =" not in text:
            if marker not in text:
                raise SystemExit("attention.py anchor for dataclass import not found")
            text = text.replace(marker, marker + "\n" + decl, 1)
    elif new_impl not in text and 'impl="reference"' in text:
        # CUDA shim did not rewrite impl; make the reference path explicit and
        # constant so Dynamo never has to inspect env/device.
        pass
    elif new_impl not in text:
        raise SystemExit("attention.py anchor for impl argument not found")

    att.write_text(text)


def patch(root_dir: pathlib.Path) -> None:
    root = root_dir / "torchtitan_npu"
    if not root.is_dir():
        raise SystemExit(f"torchtitan_npu package not found under {root_dir}")
    _patch_attention(root)
    print(f"patched block_compile compat: {root}")


if __name__ == "__main__":
    target = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/work/torchtitan-npu-bc")
    patch(target)
