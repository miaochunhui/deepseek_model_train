# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted for the DeepSeek-V4.1-Flash 100M pruned CUDA smoke test.
"""DeepSeek-V4.1-Flash pruned to ~100M parameters on CUDA (TorchTitan 0.4.0).

Uses the torchtitan-npu DeepSeek-V4.1 model implementation on a CUDA runtime
through a small compatibility shim (see scripts/patch_v41_cuda_runtime.py).
The default `base40_v32k` variant keeps the V4.1-Flash 40-layer KV/indexer
reuse topology and CSA2 / mHC / hierarchical indexer structure, while pruning
dimensions, experts and vocab to 99,867,024 parameters (vision=False, engram
disabled). `V41_VARIANT` selects structural candidates explored for the
~100M hardware-limit tuning (e.g. `wide4_topk6` = 98.13M total / 75.06M
active, `wide4_topk8` = 98.13M / 93.94M active; see
results/optimization_v41f_100m_opt/README.md).

Runtime optimization switches (fused Triton attention is applied by
scripts/patch_v41_cuda_runtime.py on CUDA): COMPILE_HCPRE, COMPILE_HCPOST,
COMPILE_ATTN, COMPILE_INDEXER_LOSS + INDEXER_LOSS_CHUNK_SIZE,
LOCAL_COMPILE_REGIONS, MIXED_PRECISION_REDUCE, MICROBATCH_MULT, LOG_FREQ,
and model.block_compile via BLOCK_COMPILE (inductor, >300s compile on the
wide 4-layer model; not used by the final recipe).

Environment overrides follow the c4_v4_gpu.py conventions.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_NPU_ROOT = os.environ.get("TORCHTITAN_NPU_ROOT", "/work/torchtitan-npu")
for _path in (_NPU_ROOT, _REPO_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

if os.environ.get("DEBUG_STACKS") == "1":
    import faulthandler

    faulthandler.dump_traceback_later(30, repeat=True)

# Pure-PyTorch TorchTitan 0.4.0 backports required by DeepSeek-V4.1.
import torchtitan_npu.patches.torchtitan.models.base.module  # noqa: E402,F401
import torchtitan_npu.patches.torchtitan.models.common.token_dispatcher  # noqa: E402,F401
import torchtitan_npu.patches.torchtitan.models.common.moe  # noqa: E402,F401
import torchtitan_npu.patches.torchtitan.models.common.rope  # noqa: E402,F401
import torchtitan_npu.patches.torchtitan.models.deepseek_v4.mhc  # noqa: E402,F401

from torchtitan.components.data import (  # noqa: E402
    ConcatThenSplitPackingConfig,
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.loss import CrossEntropyLoss  # noqa: E402
from torchtitan.components.optim import (  # noqa: E402
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import DebugConfig, TrainingConfig, derive  # noqa: E402
from torchtitan.config.parallelism import ParallelismConfig  # noqa: E402
from torchtitan.models.common.config_utils import decoder_vocab_size  # noqa: E402
from torchtitan.observability.metrics import MetricsProcessor  # noqa: E402
from torchtitan.observability.profiler import Profiler  # noqa: E402
from torchtitan.trainer import Trainer  # noqa: E402
from torchtitan_npu.models.common.alignment import (  # noqa: E402
    AlignedTextProcessor,
    compression_alignment,
)
from torchtitan_npu.models.deepseek_v4_1 import flavors as v41_flavors  # noqa: E402
from torchtitan_npu.models.deepseek_v4_1.flavors import (  # noqa: E402
    V41_CANDIDATE_SOURCE_LAYER,
    V41_FULL_COMPRESS_RATIOS,
    V41_FULL_INDEX_SOURCE_LAYERS,
    V41_KV_SOURCE_LAYERS,
    _make_v41_config,
    build_model_config,
)

_HCPOST_COMPILED = None


def _compile_extra_kwargs() -> dict:
    mode = os.environ.get("COMPILE_MODE")
    if mode:
        try:
            import torch._inductor.config as inductor_config

            inductor_config.triton.cudagraph_trees_generation_cloning = (
                os.environ.get("COMPILE_CUDAGRAPH_CLONING", "user_visible")
            )
        except Exception:
            pass
        return {"mode": mode}
    return {}


def _hcpost_forward_functional(y, residual, post, comb):
    out = post.unsqueeze(-1) * y.unsqueeze(-2) + torch.sum(
        comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=-3
    )
    return out.type_as(y)


def _install_functional_hcpost() -> None:
    global _HCPOST_COMPILED
    from torchtitan_npu.models.deepseek_v4_1 import mhc as v41_mhc

    if _HCPOST_COMPILED is None:
        _HCPOST_COMPILED = torch.compile(_hcpost_forward_functional, fullgraph=True, **_compile_extra_kwargs())
    if not getattr(v41_mhc.HcPost, "_functional_compiled", False):
        def _forward(self, y, residual, post, comb):
            return _HCPOST_COMPILED(y, residual, post, comb)
        v41_mhc.HcPost.forward = _forward
        v41_mhc.HcPost._functional_compiled = True


def _grain_read_options():
    import grain

    return grain.ReadOptions(num_threads=int(os.environ.get("READ_NUM_THREADS", "16")))


_HCPRE_COMPILED = None


def _hcpre_forward_functional(
    x, pre_mix, hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps, norm_eps
):
    """Functional HcPre forward so torch.compile shares one graph across all layers."""
    flat_tn = x.flatten(-2).float()
    rsqrt_t1 = torch.rsqrt(flat_tn.square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(flat_tn, hc_fn) * rsqrt_t1
    pre_thc, post, comb_tmcc = mixes.split(
        [hc_mult, hc_mult, hc_mult * hc_mult], dim=-1
    )
    comb = comb_tmcc.unflatten(-1, (hc_mult, hc_mult))
    pre_thc = torch.sigmoid(pre_thc * hc_scale[0] + hc_base[:hc_mult]) + hc_eps
    post = 2 * torch.sigmoid(
        post * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult]
    )
    comb = comb * hc_scale[2] + hc_base[2 * hc_mult :].view(hc_mult, hc_mult)
    comb = torch.exp(comb - comb.amax(dim=-1, keepdim=True))
    comb = comb / comb.sum(dim=-1, keepdim=True) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    collapsed = torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=-2).to(x.dtype)
    return collapsed, pre_thc, post, comb


def _install_functional_hcpre() -> None:
    global _HCPRE_COMPILED
    from torchtitan_npu.models.deepseek_v4_1 import mhc as v41_mhc

    if _HCPRE_COMPILED is None:
        _HCPRE_COMPILED = torch.compile(_hcpre_forward_functional, fullgraph=True, **_compile_extra_kwargs())
    if not getattr(v41_mhc.HcPre, "_functional_compiled", False):
        def _forward(self, x, pre_mix):
            return _HCPRE_COMPILED(
                x, pre_mix, self.hc_fn, self.hc_scale, self.hc_base,
                self.hc_mult, self.sinkhorn_iters, self.hc_eps, self.norm_eps,
            )
        v41_mhc.HcPre.forward = _forward
        v41_mhc.HcPre._functional_compiled = True


def _install_tile_mhc() -> None:
    """Replace V4.1 HcPre/HcPost with TileKernels fused CUDA kernels."""
    tk_root = os.environ.get("TILE_KERNELS_ROOT", "/work/TileKernels")
    if tk_root not in sys.path:
        sys.path.insert(0, tk_root)
    from recipes.v41_tile_mhc import HcPostTile, HcPreTile, HcPreTileDeepGEMM
    from torchtitan_npu.models.deepseek_v4_1 import mhc as v41_mhc

    hcpre_cls = (
        HcPreTileDeepGEMM
        if os.environ.get("MHC_PRENORM", "torch") == "deepgemm"
        else HcPreTile
    )
    if not getattr(v41_mhc.HcPre, "_tile_fused", False):
        def _hcpre_forward(self, x, pre_mix):
            return hcpre_cls.apply(
                x, pre_mix, self.hc_fn, self.hc_scale, self.hc_base,
                self.hc_mult, self.sinkhorn_iters, self.hc_eps, self.norm_eps,
            )
        v41_mhc.HcPre.forward = _hcpre_forward
        v41_mhc.HcPre._tile_fused = True
        v41_mhc.HcPre._functional_compiled = True
    if not getattr(v41_mhc.HcPost, "_tile_fused", False):
        def _hcpost_forward(self, y, residual, post, comb):
            return HcPostTile.apply(y, residual, post, comb)
        v41_mhc.HcPost.forward = _hcpost_forward
        v41_mhc.HcPost._tile_fused = True
        v41_mhc.HcPost._functional_compiled = True


def _install_moe_reorder_nonzero() -> None:
    """Stable expert bucketing via [E,N] prefix scan instead of CUB radix argsort."""
    from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import (
        LocalTokenDispatcher,
    )

    if getattr(LocalTokenDispatcher, "_nonzero_reorder", False):
        return

    def _local_reorder_nonzero(self, x_TD, topk_scores_TK, topk_expert_ids_TK):
        flat_ids = topk_expert_ids_TK.view(-1)
        n = flat_ids.numel()
        experts = torch.arange(self.num_experts, device=flat_ids.device)
        mask = flat_ids.unsqueeze(0) == experts.unsqueeze(1)
        sorted_idx = torch.nonzero(mask, as_tuple=False)[:, 1]
        topk_scores_sorted = topk_scores_TK.view(-1)[sorted_idx]
        token_indices = sorted_idx // self.top_k
        routed_input = x_TD[token_indices]
        return routed_input, token_indices, topk_scores_sorted

    LocalTokenDispatcher._local_reorder = _local_reorder_nonzero
    LocalTokenDispatcher._nonzero_reorder = True


def _install_tile_moe_gate() -> None:
    """Use TileKernels fused sqrtsoftplus top-k gate for the V4.1 router."""
    try:
        import torch_remat as remat
    except Exception:
        remat = None
    from torchtitan.models.common.activation import SqrtSoftplus
    from torchtitan_npu.models.deepseek_v4_1.moe import DeepSeekV41Router

    if getattr(DeepSeekV41Router, "_tile_gate", False):
        return
    tk_root = os.environ.get("TILE_KERNELS_ROOT", "/work/TileKernels")
    if tk_root not in sys.path:
        sys.path.insert(0, tk_root)
    from recipes.v41_tile_moe import MoeTopkGateTile

    original_forward = DeepSeekV41Router.forward

    def _forward(
        self,
        x_TD,
        expert_bias_E=None,
        *,
        padding_mask_T=None,
        aux_loss_denominator=None,
        **router_kwargs,
    ):
        can_fuse = (
            padding_mask_T is None
            and not router_kwargs
            and self.aux_loss is None
            and self.route_norm
            and getattr(self, "sorted_topk", False)
            and isinstance(self.score_func, SqrtSoftplus)
            and getattr(self, "bias_vl", None) is None
        )
        if not can_fuse:
            return original_forward(
                self,
                x_TD,
                expert_bias_E,
                padding_mask_T=padding_mask_T,
                aux_loss_denominator=aux_loss_denominator,
                **router_kwargs,
            )
        gate_TE = self.gate(x_TD)
        if remat is not None:
            try:
                remat.recompute_needs_tensor(gate_TE)
            except Exception:
                pass
        topk_scores_TK, topk_ids = MoeTopkGateTile.apply(
            gate_TE, expert_bias_E, self.top_k, self.route_scale
        )
        routing_map_TE = torch.zeros_like(gate_TE, dtype=torch.bool).scatter_(
            -1, topk_ids, True
        )
        if self.training:
            recomputing = False
            if remat is not None:
                try:
                    recomputing = bool(remat.is_recomputing())
                except Exception:
                    recomputing = False
            if not recomputing:
                with torch.no_grad():
                    self.tokens_per_expert_E.add_(routing_map_TE.sum(dim=0))
        return topk_scores_TK, topk_ids, routing_map_TE

    DeepSeekV41Router.forward = _forward
    DeepSeekV41Router._tile_gate = True


def _install_compile_friendly_reorder() -> None:
    """Traceable stable expert reorder (fixed-shape topk keys), safe for CUDA graphs."""
    from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import (
        LocalTokenDispatcher,
    )

    if getattr(LocalTokenDispatcher, "_compile_reorder", False):
        return

    def _reorder(self, x_TD, topk_scores_TK, topk_expert_ids_TK):
        values_1d = topk_expert_ids_TK.view(-1).to(torch.int64)
        n = values_1d.numel()
        keys = values_1d * n + torch.arange(n, device=values_1d.device)
        idx = keys.topk(n, largest=False, sorted=True).indices
        topk_scores_sorted = topk_scores_TK.view(-1)[idx]
        token_indices = idx // self.top_k
        routed_input = x_TD[token_indices]
        return routed_input, token_indices, topk_scores_sorted

    LocalTokenDispatcher._local_reorder = _reorder
    LocalTokenDispatcher._compile_reorder = True


def _install_fixed_attention_metadata() -> None:
    """Fixed-shape packed-document metadata (for CUDA graph capture)."""
    from torchtitan.models.common.attention.attention import (
        create_varlen_metadata_for_document,
    )
    from torchtitan_npu.models.deepseek_v4_1 import attention as v41_attn

    cfg_cls = v41_attn.CompressedSparseInnerAttention2.Config
    if getattr(cfg_cls, "_fixed_metadata", False):
        return

    def build_attention_metadata(
        self,
        positions,
        *,
        padding_mask=None,
        max_num_documents=None,
        max_context_length=None,
    ):
        bounds = create_varlen_metadata_for_document(
            positions,
            padding_mask=padding_mask,
            max_num_documents=max_num_documents,
            max_context_length=max_context_length,
        ).cu_seq_q
        pooled = (
            bounds
            if self.compress_ratio <= 1
            else (bounds // self.compress_ratio).to(torch.int32)
        )
        q, swa_k, cmp_k = v41_attn.build_v41_frames(
            bounds, pooled, self.compress_ratio
        )
        return v41_attn.DeepSeekV41Metadata(
            cu_seq_q=bounds,
            cu_seq_k=pooled,
            position_k=positions,
            ratio=self.compress_ratio,
            q=q,
            swa_k=swa_k,
            cmp_k=cmp_k,
        )

    cfg_cls.build_attention_metadata = build_attention_metadata
    cfg_cls._fixed_metadata = True


def _install_dense_grouped_linear() -> None:
    """Replace torch._grouped_mm with a CUDA-graph-safe masked dense GEMM loop."""
    from torchtitan.models.common.linear import GroupedLinear
    from recipes.v41_grouped import GroupedLinearDense

    if getattr(GroupedLinear, "_dense_grouped", False):
        return

    def _forward(self, input_RI, offsets_E):
        output_shape = self.weight.shape[1:-1]
        weight_EOI = self.weight.flatten(1, -2)
        output_RO = GroupedLinearDense.apply(input_RI, weight_EOI, offsets_E)
        return output_RO.reshape(*output_RO.shape[:-1], *output_shape)

    GroupedLinear.forward = _forward
    GroupedLinear._dense_grouped = True


V41_100M_FLAVOR = "deepseek_v4_1_100m_text"
V41_100M_PARAMS = 99_867_024


def _v41_100m_config():
    """V4.1-Flash architecture pruned to ~100M params; variant selected by V41_VARIANT."""
    variant = os.environ.get("V41_VARIANT", "base40_v32k")
    # Topology presets: (compress_ratios, kv_source_layers, index_source_layers, candidate_source_layer)
    topo40 = (V41_FULL_COMPRESS_RATIOS, V41_KV_SOURCE_LAYERS, V41_FULL_INDEX_SOURCE_LAYERS, V41_CANDIDATE_SOURCE_LAYER)
    topo16 = ((0, 0) + (2,) * 14, (2,), (2, 10), 2)
    topo20 = ((0, 0) + (2,) * 18, (2,), (2, 10), 2)
    topo12 = ((0, 0) + (2,) * 10, (2,), (2,), 2)
    topo8 = ((0, 0) + (2,) * 6, (2,), (2,), 2)
    topo6 = ((0, 0) + (2,) * 4, (2,), (2,), 2)
    topo4 = ((0, 0) + (2,) * 2, (2,), (2,), 2)
    variants = {
        "base40_v32k": dict(n_layers=40, dim=256, n_heads=4, head_dim=64, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=256, num_experts=8, top_k=2, vocab_size=32768, topology=topo40),
        "base40_v2k_E10": dict(n_layers=40, dim=256, n_heads=4, head_dim=64, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=256, num_experts=10, top_k=2, vocab_size=2048, topology=topo40),
        "base40_v2k_hd128_E8": dict(n_layers=40, dim=256, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=256, num_experts=8, top_k=2, vocab_size=2048, topology=topo40),
        "base40_v2k_hd128_E9": dict(n_layers=40, dim=256, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=256, num_experts=9, top_k=2, vocab_size=2048, topology=topo40),
        "wide16_hd64_v32k": dict(n_layers=16, dim=512, n_heads=4, head_dim=64, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=256, num_experts=8, top_k=2, vocab_size=32768, topology=topo16),
        "wide16_hd128_v32k": dict(n_layers=16, dim=512, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=256, num_experts=8, top_k=2, vocab_size=32768, topology=topo16),
        "wide16_hd128_v2k_inter384": dict(n_layers=16, dim=512, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=384, num_experts=8, top_k=2, vocab_size=2048, topology=topo16),
        "wide16_hd128_v2k_inter448": dict(n_layers=16, dim=512, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=448, num_experts=8, top_k=2, vocab_size=2048, topology=topo16),
        "wide12_hd128_v2k_inter512": dict(n_layers=12, dim=512, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=512, num_experts=8, top_k=2, vocab_size=2048, topology=topo12),
        "wide20_hd128_v2k_inter384": dict(n_layers=20, dim=384, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=384, num_experts=8, top_k=2, vocab_size=2048, topology=topo20),
        "med16_E4_hd128_v2k_inter768": dict(n_layers=16, dim=512, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=768, num_experts=4, top_k=2, vocab_size=2048, topology=topo16),
        "med16_E4_hd128_v2k_inter896": dict(n_layers=16, dim=512, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=896, num_experts=4, top_k=2, vocab_size=2048, topology=topo16),
        "med12_E4_hd128_v2k_inter1024": dict(n_layers=12, dim=512, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=1024, num_experts=4, top_k=2, vocab_size=2048, topology=topo12),
        "wide12_v8k_inter512": dict(n_layers=12, dim=512, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=512, num_experts=8, top_k=2, vocab_size=8192, topology=topo12),
        "wide8_dim768_inter512_v4k": dict(n_layers=8, dim=768, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=512, num_experts=8, top_k=2, vocab_size=4096, topology=topo8),
        "med16_E4_inter704_v2k": dict(n_layers=16, dim=512, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=704, num_experts=4, top_k=2, vocab_size=2048, topology=topo16),
        "wide16_hd128_inter384_v4k": dict(n_layers=16, dim=512, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=384, num_experts=8, top_k=2, vocab_size=4096, topology=topo16),
        "wide12_hd256_nh2_v2k_inter512": dict(n_layers=12, dim=512, n_heads=2, head_dim=256, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=512, num_experts=8, top_k=2, vocab_size=2048, topology=topo12),
        "wide6_dim1024_hd128_inter512_v4k": dict(n_layers=6, dim=1024, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=512, num_experts=8, top_k=2, vocab_size=4096, topology=topo6),
        "wide4_dim1024_hd128_inter768_v4k": dict(n_layers=4, dim=1024, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=768, num_experts=8, top_k=2, vocab_size=4096, topology=topo4),
        "wide4_topk4": dict(n_layers=4, dim=1024, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=768, num_experts=8, top_k=4, vocab_size=4096, topology=topo4),
        "wide4_topk6": dict(n_layers=4, dim=1024, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=768, num_experts=8, top_k=6, vocab_size=4096, topology=topo4),
        "wide4_topk8": dict(n_layers=4, dim=1024, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=768, num_experts=8, top_k=8, vocab_size=4096, topology=topo4),
        "wide6_topk4": dict(n_layers=6, dim=1024, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=512, num_experts=8, top_k=4, vocab_size=4096, topology=topo6),
        "wide6_topk6": dict(n_layers=6, dim=1024, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=512, num_experts=8, top_k=6, vocab_size=4096, topology=topo6),
        "wide4_E4_inter1424_v4k": dict(n_layers=4, dim=1024, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=1424, num_experts=4, top_k=2, vocab_size=4096, topology=topo4),
        "wide4_E4_topk3_i960_v4k": dict(n_layers=4, dim=1024, n_heads=4, head_dim=128, q_lora_rank=128, o_lora_rank=128, n_groups=4, index_n_heads=8, index_head_dim=32, index_topk=32, moe_inter_dim=960, num_experts=4, top_k=3, vocab_size=4096, topology=topo4),
    }
    v = dict(variants[variant])
    cr, kv, idxs, cand = v.pop("topology")
    return _make_v41_config(
        **v,
        rope_head_dim=16,
        candidate_topk_blocks=4,
        vision_dim=128,
        vision_heads=8,
        vision_inter_dim=256,
        max_seq_len=4096,
        window_size=128,
        norm_eps=1e-20,
        hc_mult=4,
        num_shared_experts=1,
        route_scale=1.5,
        route_norm=True,
        load_balance_coeff=0.001,
        sinkhorn_iters=20,
        hc_eps=1e-6,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        rope_factor=16.0,
        original_seq_len=65536,
        vision_layers=32,
        patch_size=14,
        downsample_ratio=3,
        compress_ratios=cr,
        kv_source_layers=kv,
        index_source_layers=idxs,
        candidate_source_layer=cand,
        vision=False,
    )

def _install_cuda_dispatcher_compile_shim() -> None:
    """Expose the compiled-reorder helper without importing NPU-only ops."""
    import types
    from types import MethodType

    from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import (
        AllToAllTokenDispatcher,
        LocalTokenDispatcher,
    )

    mod_name = "torchtitan_npu.override.common.token_dispatcher"
    if mod_name in sys.modules and getattr(sys.modules[mod_name], "_cuda_shim", False):
        return

    def _compile_friendly_local_reorder(
        self, x_TD, topk_scores_TK, topk_expert_ids_TK
    ):
        n = topk_expert_ids_TK.numel()
        values_1d = topk_expert_ids_TK.view(-1).to(torch.int64)
        keys = values_1d * n + torch.arange(n, device=values_1d.device)
        token_indices_experts_sorted_N = keys.topk(
            n, largest=False, sorted=True
        ).indices
        topk_scores_experts_sorted_N = topk_scores_TK.view(-1)[
            token_indices_experts_sorted_N
        ]
        token_indices_experts_sorted_N = token_indices_experts_sorted_N // self.top_k
        routed_input_ND = x_TD[token_indices_experts_sorted_N]
        return (
            routed_input_ND,
            token_indices_experts_sorted_N,
            topk_scores_experts_sorted_N,
        )

    def configure_dispatchers_for_compile(model, *, eager_all_to_all):
        for dispatcher in model.modules():
            if isinstance(dispatcher, (LocalTokenDispatcher, AllToAllTokenDispatcher)):
                dispatcher._local_reorder = MethodType(
                    _compile_friendly_local_reorder, dispatcher
                )
            if (
                eager_all_to_all
                and isinstance(dispatcher, AllToAllTokenDispatcher)
                and dispatcher.ep_mesh is not None
            ):
                for name in ("dispatch", "combine"):
                    setattr(
                        dispatcher,
                        name,
                        torch.compiler.disable(getattr(dispatcher, name)),
                    )

    shim = types.ModuleType(mod_name)
    shim.configure_dispatchers_for_compile = configure_dispatchers_for_compile
    shim._cuda_shim = True
    sys.modules[mod_name] = shim


def _register_flavor() -> None:
    if V41_100M_FLAVOR not in v41_flavors.MODEL_FLAVORS:
        v41_flavors.MODEL_FLAVORS[V41_100M_FLAVOR] = _v41_100m_config


def _c4_test_dataset(data_file: str, alignment: int) -> SingleDatasetConfig:
    return SingleDatasetConfig(
        source=HuggingFaceRandomAccessSource.Config(
            path="json",
            split="train",
            load_dataset_kwargs={"data_files": data_file},
        ),
        processor=AlignedTextProcessor.Config(per_doc_alignment=alignment),
        post_filters=(lambda sample: sample is not None,),
    )


def deepseek_v4_1_100m_c4_gpu() -> Trainer.Config:
    steps = int(os.environ.get("TRAIN_STEPS", "10"))
    seq_len = int(os.environ.get("SEQ_LEN", "2048"))
    microbatch_mult = int(os.environ.get("MICROBATCH_MULT", "1"))
    dp_replicate_degree = int(os.environ.get("DP_REPLICATE_DEGREE", "8"))
    dp_shard_degree = int(os.environ.get("DP_SHARD_DEGREE", "1"))
    ep_degree = int(os.environ.get("EP_DEGREE", "1"))
    data_file = os.environ.get(
        "C4_DATA_FILE", os.path.join(_REPO_ROOT, "data/c4_test/data.json")
    )
    tokenizer_dir = os.environ.get(
        "TOKENIZER_DIR", os.path.join(_REPO_ROOT, "assets/deepseek_v3")
    )
    dump_folder = os.environ.get(
        "DUMP_FOLDER", os.path.join(_REPO_ROOT, "outputs")
    )
    log_freq = int(os.environ.get("LOG_FREQ", "1"))
    max_num_documents = int(os.environ.get("MAX_NUM_DOCUMENTS", "128"))

    _register_flavor()
    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=dp_replicate_degree,
        data_parallel_shard_degree=dp_shard_degree,
        expert_parallel_degree=ep_degree,
        fsdp_reshard_after_forward=os.environ.get("FSDP_RESHARD", "always"),
    )
    model_config = build_model_config(
        V41_100M_FLAVOR,
        parallelism=parallelism,
        seq_len=seq_len,
        tokenizer_path=os.path.join(tokenizer_dir, "tokenizer.json"),
    )
    model_config = derive(
        model_config,
        type(model_config),
        fp32_param_patterns=(
            "layers.*.hc_attn_pre.*",
            "layers.*.hc_ffn_pre.*",
            "layers.*.attention.attn_sink",
        ),
        local_compile_regions=[
            x.strip()
            for x in os.environ.get("LOCAL_COMPILE_REGIONS", "").split(",")
            if x.strip()
        ],
    )
    if os.environ.get("BLOCK_COMPILE", "0") == "1":
        from types import SimpleNamespace

        _install_cuda_dispatcher_compile_shim()

        model_config = derive(
            model_config,
            type(model_config),
            block_compile=SimpleNamespace(
                backend=os.environ.get("BLOCK_COMPILE_BACKEND", "inductor"),
                fullgraph=os.environ.get("BLOCK_COMPILE_FULLGRAPH", "1") == "1",
            ),
        )
    mhc_backend = os.environ.get("MHC_BACKEND", "compiled")
    if mhc_backend == "tile":
        _install_tile_mhc()
    elif mhc_backend == "tile_opt":
        tk_root = os.environ.get("TILE_KERNELS_ROOT", "/work/TileKernels")
        if tk_root not in sys.path:
            sys.path.insert(0, tk_root)
        from recipes.v41_tile_mhc_opt import install_tile_mhc_opt

        install_tile_mhc_opt()
    if os.environ.get("MOE_REORDER", "") == "nonzero":
        _install_moe_reorder_nonzero()
    if os.environ.get("MOE_REORDER", "") == "compile":
        _install_compile_friendly_reorder()
    if os.environ.get("MOE_GATE", "") == "tile":
        _install_tile_moe_gate()
    if os.environ.get("FIXED_ATTN_METADATA", "0") == "1":
        _install_fixed_attention_metadata()
    moe_linear = os.environ.get("MOE_LINEAR", "")
    if moe_linear == "dense":
        _install_dense_grouped_linear()
    elif moe_linear == "dg":
        from recipes.v41_grouped_dg import install_grouped_linear_dg

        install_grouped_linear_dg()
    elif moe_linear == "mega":
        from recipes.v41_moe_mega import install_v41_moe_mega

        install_v41_moe_mega()
    if os.environ.get("ATTN_SM120", "0") == "1":
        from recipes.v41_attn_sm120 import install_v41_attn_sm120

        install_v41_attn_sm120()
    if os.environ.get("COMPILE_HCPRE", "0") == "1":
        _install_functional_hcpre()
    if os.environ.get("COMPILE_HCPOST", "0") == "1":
        _install_functional_hcpost()
    if os.environ.get("COMPILE_MHC", "0") == "1":
        import torch
        from torchtitan_npu.models.deepseek_v4_1 import mhc as v41_mhc
        for cls in (v41_mhc.HcPre, v41_mhc.HcPost):
            if not getattr(cls, "_v41_compiled", False):
                cls.forward = torch.compile(cls.forward, fullgraph=True)
                cls._v41_compiled = True
    if os.environ.get("COMPILE_ATTN", "0") == "1":
        import torch
        from torchtitan_npu.models.deepseek_v4_1 import attention as v41_attn
        for cls in (v41_attn.CompressedSparseInnerAttention2,):
            if not getattr(cls, "_v41_compiled", False):
                cls.forward = torch.compile(cls.forward, fullgraph=True)
                cls._v41_compiled = True
    if os.environ.get("COMPILE_INDEXER_LOSS", "0") == "1":
        import torch
        from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss
        if not getattr(SparseIndexerLoss, "_v41_compiled", False):
            SparseIndexerLoss._teacher = torch.compile(SparseIndexerLoss._teacher, fullgraph=True)
            SparseIndexerLoss._logged_kl = torch.compile(SparseIndexerLoss._logged_kl, fullgraph=True)
            SparseIndexerLoss._v41_compiled = True
    chunk = int(os.environ.get("INDEXER_LOSS_CHUNK_SIZE", "0"))
    if chunk > 0:
        from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss
        for _, cfg, _, _ in model_config.traverse(SparseIndexerLoss.Config):
            cfg.chunk_size = chunk
    tile_indexer = os.environ.get("TILE_INDEXER", "0")
    if tile_indexer == "1":
        from recipes.v41_tile_indexer import install_v41_tile_indexer

        install_v41_tile_indexer(
            tile_teacher=os.environ.get("TILE_INDEXER_TEACHER", "1") == "1",
            tile_inner=os.environ.get("TILE_INDEXER_INNER", "1") == "1",
        )
    elif tile_indexer in ("tc", "2"):
        from recipes.v41_tile_indexer_tc import install_v41_tile_indexer_tc

        install_v41_tile_indexer_tc(
            tile_teacher=os.environ.get("TILE_INDEXER_TEACHER", "1") == "1",
            tile_inner=os.environ.get("TILE_INDEXER_INNER", "1") == "1",
        )
    alignment = compression_alignment(model_config.compress_ratios)
    loss_config = CrossEntropyLoss.Config(
        global_vocab_size=decoder_vocab_size(model_config),
    )
    profiler = Profiler.Config(
        enable_profiling=os.environ.get("ENABLE_PROFILER", "0") == "1",
        save_traces_folder=os.environ.get("PROFILE_DIR", "profiling"),
        profile_freq=int(os.environ.get("PROFILE_FREQ", "2")),
        profiler_warmup=int(os.environ.get("PROFILE_WARMUP", "1")),
        profiler_active=int(os.environ.get("PROFILE_ACTIVE", "1")),
    )
    training_kwargs = dict(
        dtype=os.environ.get("TRAIN_DTYPE", "float32"),
        disable_cuda_graphs=os.environ.get("DISABLE_CUDA_GRAPHS", "1") == "1",
        cuda_graph_per_microbatch_group=os.environ.get("CUDA_GRAPH_PER_MICROBATCH_GROUP", "0") == "1",
        max_context_length=seq_len,
        num_tokens_per_microbatch_per_dp_rank=microbatch_mult * seq_len,
        steps=steps,
    )
    if os.environ.get("MIXED_PRECISION_REDUCE"):
        training_kwargs["mixed_precision_reduce"] = os.environ["MIXED_PRECISION_REDUCE"]
    return Trainer.Config(
        hf_assets_path=tokenizer_dir,
        loss=loss_config,
        metrics=MetricsProcessor.Config(
            log_freq=log_freq,
            enable_tensorboard=os.environ.get("ENABLE_TENSORBOARD", "1") == "1",
            save_tb_folder="tb",
        ),
        profiler=profiler,
        model=model_config,
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(
                dataset=_c4_test_dataset(data_file, alignment)
            ),
            max_num_documents=max_num_documents,
            num_prefetch_microbatches=int(os.environ.get("NUM_PREFETCH_MICROBATCHES", "2")),
            read_options=_grain_read_options(),
        ),
        optim=Optim.Config(
            enable_cuda_graph=os.environ.get("OPTIM_CUDA_GRAPH", "0") == "1",
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=r".*",
                        lr=float(os.environ.get("LR", "8e-4")),
                        betas=(0.9, 0.95),
                        eps=1e-8,
                        weight_decay=0.1,
                    )
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=int(os.environ.get("LR_WARMUP_STEPS", "2")),
                decay_ratio=float(os.environ.get("LR_DECAY_RATIO", "0.8")),
                decay_type=os.environ.get("LR_DECAY_TYPE", "linear"),
                min_lr_factor=float(os.environ.get("LR_MIN_LR_FACTOR", "0.0")),
                total_steps=(
                    int(os.environ["LR_TOTAL_STEPS"])
                    if os.environ.get("LR_TOTAL_STEPS")
                    else None
                ),
            ),
        ),
        training=TrainingConfig(**training_kwargs),
        parallelism=parallelism,
        activation_remat=None,
        checkpointer=None,
        dump_folder=dump_folder,
        debug=DebugConfig(
            seed=42,
            print_config=os.environ.get("DEBUG_CONFIG", "0") == "1",
            save_config_file="job_config.json",
            enable_structured_logging=os.environ.get("ENABLE_STRUCTURED_LOGGING", "1") == "1",
        ),
    )
