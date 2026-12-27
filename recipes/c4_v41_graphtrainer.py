# Copyright (c) Meta Platforms, Inc. and affiliates.
# Minimal upstream GraphTrainer recipe for the DeepSeek-V4.1-Flash base40_v32k
# pruned ~100M model on CUDA (8 GPU, EP=1, DDP replicate=8).
"""Whole-step FX GraphTrainer entry for the V4.1 base40_v32k CUDA model.

The model/data/optimizer are the same base recipe used by the eager CUDA runs
(``recipes.c4_v41_gpu``); this module only adds the upstream GraphTrainer
wrapper:

* the model config is converted to ``GraphTrainerDeepSeekV41Model.Config`` with
  ``to_graph_trainer_config`` (empty ``local_compile_regions`` and functional
  WGRAD accumulation);
* fixed-shape packed attention metadata and the compile-friendly stable expert
  reorder are enabled before the model is built;
* attention uses attn-gym's eager ``impl="reference"`` path (the fused
  autograd.Function backend is not make_fx-traceable);
* EP is 1 and the whole step is captured/replayed by upstream ``GraphTrainer``.

Environment knobs (defaults are the validated minimal recipe):
  GT_MEMORY_POLICY=full|default|none    (default: full)
  GT_ENABLE_PASSES=1|0                  (default: 1)
  GT_INDUCTOR_COMPILATION=regional|full (default: regional)
  GT_PASS_PIPELINE=default|mutation-functionalization (default: default)
  GT_DISABLE_PASSES=name,name           (default: empty)
  GT_FULL_RECOMPUTE_SAVE_OPS=...        (default: empty)
  GT_EP_OVERLAP=0|1                     (default: 0; must stay 0 for EP=1)
"""

from __future__ import annotations

import os

# Importing the shared CUDA recipe installs the pure-PyTorch TorchTitan 0.4.0
# backports (module precision, token dispatcher, MoE, RoPE, DeepSeek mHC) and
# defines the base40_v32k model/data/optimizer configuration.
from recipes import c4_v41_gpu as _base_recipe

from torchtitan.experiments.graph_trainer.configs import (
    EpOverlapConfig,
    GraphTrainerCompileConfig,
    to_graph_trainer_config,
)
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer


def _set_defaults() -> None:
    # Fixed-shape metadata is required so GraphTrainer's traced graph has a
    # stable input pytree across steps; the compile-friendly reorder keeps the
    # MoE dispatch traceable under FakeTensor/make_fx.
    os.environ.setdefault("V41_VARIANT", "base40_v32k")
    os.environ.setdefault("SEQ_LEN", "2048")
    os.environ.setdefault("MICROBATCH_MULT", "4")
    os.environ.setdefault("DP_REPLICATE_DEGREE", "8")
    os.environ.setdefault("DP_SHARD_DEGREE", "1")
    os.environ.setdefault("EP_DEGREE", "1")
    os.environ.setdefault("FIXED_ATTN_METADATA", "1")
    os.environ.setdefault("MOE_REORDER", "compile")
    os.environ.setdefault("V41_ATTN_IMPL", "reference")
    os.environ.setdefault("MAX_NUM_DOCUMENTS", "128")
    os.environ.setdefault("MIXED_PRECISION_REDUCE", "bfloat16")
    # Outer GraphTrainer CUDA Graph capture cannot tolerate torch._grouped_mm's
    # internal unpinned host<->device copy; use the masked-dense MoE path when
    # graph capture is enabled (the true grouped DG path is used by the main
    # eager+graph recipe instead, since its custom ops are not make_fx-traceable).
    if os.environ.get("DISABLE_CUDA_GRAPHS", "1") == "0":
        os.environ.setdefault("MOE_LINEAR", "dense")
    # GraphTrainer traces one joint forward/loss/backward graph; single-region
    # torch.compile / fused autograd paths are not used here.
    os.environ.setdefault("COMPILE_HCPRE", "0")
    os.environ.setdefault("COMPILE_HCPOST", "0")
    os.environ.setdefault("COMPILE_MHC", "0")
    os.environ.setdefault("COMPILE_ATTN", "0")
    os.environ.setdefault("COMPILE_INDEXER_LOSS", "0")
    os.environ.setdefault("LOCAL_COMPILE_REGIONS", "")
    os.environ.setdefault("DISABLE_CUDA_GRAPHS", "1")
    if os.environ.get("DISABLE_CUDA_GRAPHS", "1") != "1":
        # aten._grouped_mm performs an unpinned CPU<->CUDA copy on this stack and
        # cannot be captured inside the outer CUDA graph; the traceable masked
        # dense MoE path removes that blocker (and matches the fused reference).
        os.environ.setdefault("MOE_LINEAR", "dense")
    # One Sinkhorn/attention/indexer-loss chunk covers the whole packed row,
    # keeping the traced graph compact without changing the math.
    if "INDEXER_LOSS_CHUNK_SIZE" not in os.environ:
        seq_len = int(os.environ.get("SEQ_LEN", "2048"))
        os.environ["INDEXER_LOSS_CHUNK_SIZE"] = str(
            seq_len * int(os.environ.get("MICROBATCH_MULT", "4"))
        )


def deepseek_v4_1_graphtrainer_c4_gpu() -> GraphTrainer.Config:
    _set_defaults()

    ep_degree = int(os.environ.get("EP_DEGREE", "1"))
    if ep_degree != 1:
        raise ValueError(f"GraphTrainer V4.1 CUDA recipe requires EP_DEGREE=1 (got {ep_degree}).")
    if os.environ.get("V41_ATTN_IMPL", "reference") != "reference":
        raise ValueError(
            "GraphTrainer V4.1 CUDA recipe requires V41_ATTN_IMPL=reference; "
            "attn-gym's fused autograd.Function is not make_fx-traceable."
        )

    # Build the base Trainer.Config (base40_v32k, MB4, seed42, DDP replicate 8),
    # installing the fixed-metadata and stable-reorder shims via its env knobs.
    base = _base_recipe.deepseek_v4_1_100m_c4_gpu()

    # GraphTrainer projection: swaps in GraphTrainerDeepSeekV41Model.Config,
    # clears local_compile_regions and disables in-place WGRAD accumulation.
    from torchtitan_npu.models.deepseek_v4_1.model import GraphTrainerDeepSeekV41Model

    graph = to_graph_trainer_config(base, GraphTrainerDeepSeekV41Model.Config)

    pass_pipeline = os.environ.get("GT_PASS_PIPELINE", "default")
    if pass_pipeline == "mutation-functionalization":
        # Optional V4.1 NPU backport pass; keeps the recipe usable with it.
        import torchtitan_npu.patches.torchtitan.experiments.graph_trainer.functionalize_recompute_mutations  # noqa: F401

    graph.compile = GraphTrainerCompileConfig(
        enable_passes=os.environ.get("GT_ENABLE_PASSES", "1") == "1",
        memory_policy=os.environ.get("GT_MEMORY_POLICY", "full"),
        inductor_compilation=os.environ.get("GT_INDUCTOR_COMPILATION", "regional"),
        pass_pipeline=pass_pipeline,
        full_recompute_save_ops=os.environ.get("GT_FULL_RECOMPUTE_SAVE_OPS", ""),
        disable_passes=[
            name.strip()
            for name in os.environ.get("GT_DISABLE_PASSES", "").split(",")
            if name.strip()
        ],
        ep_overlap=EpOverlapConfig(
            enabled=os.environ.get("GT_EP_OVERLAP", "0") == "1",
            chunk_dim="seq",
            module_fqn="layers.*.feed_forward",
        ),
    )
    return graph
