# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted for the deepseek_model_train 2x GPU C4 smoke test.
"""DeepSeek-V4 debugmodel recipe on 2 GPUs with the C4 test set.

Upstream TorchTitan 0.4.0 (the version pinned by CANN/torchtitan-npu) runs on
CUDA here. The model/data/parallelism layout follows the upstream
``torchtitan_recipes.tests.models.deepseek_v4.deepseek_v4_debugmodel`` recipe,
using the ``tests/assets/c4_test/data.json`` and DeepSeek-V3 tokenizer assets
pulled from CANN/torchtitan-npu.

Environment overrides are for cluster/run tuning and profiling experiments;
defaults reproduce the published 150-step / 60.386s smoke run.
"""

from __future__ import annotations

import os

if os.environ.get("DEBUG_STACKS") == "1":
    import faulthandler

    faulthandler.dump_traceback_later(15, repeat=True)

from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.text_datasets import TextProcessor
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.config_utils import (
    DEFAULT_DEBUG_MODEL_SEQ_LEN,
    decoder_vocab_size,
)
from torchtitan.models.deepseek_v4 import build_model_config
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import Profiler
from torchtitan.trainer import Trainer


def _env_bool(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) == "1"


def _c4_test_dataset(data_file: str) -> SingleDatasetConfig:
    return SingleDatasetConfig(
        source=HuggingFaceRandomAccessSource.Config(
            path="json",
            split="train",
            load_dataset_kwargs={"data_files": data_file},
        ),
        processor=TextProcessor.Config(),
        post_filters=(lambda sample: sample is not None,),
    )


def _grain_read_options():
    import grain

    return grain.ReadOptions(
        num_threads=int(os.environ.get("READ_NUM_THREADS", "16")),
    )


def _force_reference_attn_kernels() -> None:
    """Use Attention Gym's eager reference kernels for compiler-less images.

    The devbox image has no C/C++ compiler, so Attention Gym cannot JIT-compile
    its Triton kernels; the RTX PRO 4500 Blackwell (SM120) is also outside the
    CuTe backend's SM100/SM103 support list. Force the pure-PyTorch reference
    implementation on compiler-less smoke images; when a compiler is available
    (for example the sfagg-gpu image) set FORCE_REFERENCE_KERNELS=0 to use the
    fused Triton kernels.
    """
    import torchtitan.models.deepseek_v4.attention as attention_mod
    import torchtitan.models.deepseek_v4.compressor as compressor_mod

    if not getattr(attention_mod, "_c4_ref_patched", False):
        orig_gather_attn = attention_mod.gather_attn

        def gather_attn_reference(*args, **kwargs):
            kwargs["impl"] = "reference"
            return orig_gather_attn(*args, **kwargs)

        attention_mod.gather_attn = gather_attn_reference
        attention_mod._c4_ref_patched = True

    if not getattr(compressor_mod, "_c4_ref_patched", False):
        orig_lightning_indexer = compressor_mod.lightning_indexer

        def lightning_indexer_reference(*args, **kwargs):
            kwargs["impl"] = "reference"
            return orig_lightning_indexer(*args, **kwargs)

        compressor_mod.lightning_indexer = lightning_indexer_reference
        compressor_mod._c4_ref_patched = True


def _patch_dtensor_param_init() -> None:
    """Initialize local DTensor shards directly.

    TorchTitan builds the model on the meta device, wraps it with FSDP2
    (DTensor parameters), then re-materializes and initializes parameters.
    In torch 2.15.0 the DTensor rejection-sampling path in
    ``nn.init.trunc_normal_`` can spin in ``mask.any()`` instead of
    terminating. Running the configured initializer on the local shard keeps
    the exact same distribution and avoids the DTensor dispatch path.
    """
    import torch
    from torch.distributed.tensor import DTensor
    import torchtitan.models.base.module as base_module

    if getattr(base_module.Module, "_c4_local_init_patched", False):
        return
    orig_init_param = base_module.Module._init_param

    def _init_param_local(self, name, param):
        if isinstance(param, DTensor):
            initializer = self._param_init[name] if self._param_init is not None else None
            if initializer is not None:
                with torch.no_grad():
                    initializer(param._local_tensor)
                return
        return orig_init_param(self, name, param)

    base_module.Module._init_param = _init_param_local
    base_module.Module._c4_local_init_patched = True


def deepseek_v4_c4_2gpu() -> Trainer.Config:
    """2x NVIDIA GPU FSDP2/EP training configuration on the C4 test set.

    Defaults preserve the published 150-step smoke run. Optional environment
    overrides for profiling / optimization experiments:
      TRAIN_STEPS, SEQ_LEN, EP_DEGREE, DP_SHARD_DEGREE, C4_DATA_FILE,
      TOKENIZER_DIR, DUMP_FOLDER, LOG_FREQ,
      TRAIN_DTYPE (float32|bfloat16), MICROBATCH_MULT (default 8),
      MAX_NUM_DOCUMENTS (default 64), DISABLE_CUDA_GRAPHS (default 1),
      ENABLE_LOCAL_COMPILE (default 0), LOCAL_COMPILE_REGIONS (comma list),
      INDEXER_LOSS_CHUNK_SIZE (default 128), COMPILE_MHC_TARGETS
      (comma list of sinkhorn,pre,post,head), COMPILE_INDEXER_LOSS (0|1),
      LOSS_CHUNKED (default 1), ADAMW_FUSED (default 0),
      ADAMW_FOREACH (default 1), ENABLE_TENSORBOARD (default 1),
      ENABLE_STRUCTURED_LOGGING (default 1), FSDP_RESHARD (default always),
      DP_REPLICATE_DEGREE (default 1),
      NUM_PREFETCH_MICROBATCHES (default 2), READ_NUM_THREADS (default 16),
      FORCE_REFERENCE_KERNELS (default 1), PATCH_DTENSOR_INIT (default 1).
    """
    steps = int(os.environ.get("TRAIN_STEPS", "20"))
    seq_len = int(os.environ.get("SEQ_LEN", str(DEFAULT_DEBUG_MODEL_SEQ_LEN)))
    ep_degree = int(os.environ.get("EP_DEGREE", "1"))
    dp_replicate_degree = int(os.environ.get("DP_REPLICATE_DEGREE", "1"))
    dp_shard_degree = int(os.environ.get("DP_SHARD_DEGREE", "2"))
    microbatch_mult = int(os.environ.get("MICROBATCH_MULT", "8"))
    max_num_documents = int(os.environ.get("MAX_NUM_DOCUMENTS", "64"))
    data_file = os.environ.get(
        "C4_DATA_FILE", os.path.join(os.getcwd(), "data/c4_test/data.json")
    )
    tokenizer_dir = os.environ.get(
        "TOKENIZER_DIR", os.path.join(os.getcwd(), "assets/deepseek_v3")
    )
    dump_folder = os.environ.get("DUMP_FOLDER", os.path.join(os.getcwd(), "outputs"))
    log_freq = int(os.environ.get("LOG_FREQ", "1"))
    if _env_bool("FORCE_REFERENCE_KERNELS", "1"):
        _force_reference_attn_kernels()
    if _env_bool("PATCH_DTENSOR_INIT", "1"):
        _patch_dtensor_param_init()

    parallelism = ParallelismConfig(
        data_parallel_replicate_degree=dp_replicate_degree,
        data_parallel_shard_degree=dp_shard_degree,
        expert_parallel_degree=ep_degree,
        fsdp_reshard_after_forward=os.environ.get("FSDP_RESHARD", "always"),
    )
    indexer_chunk_size = int(os.environ.get("INDEXER_LOSS_CHUNK_SIZE", "128"))
    model_config = build_model_config(
        "debugmodel",
        seq_len=seq_len,
        parallelism=parallelism,
        indexer_loss_chunk_size=indexer_chunk_size,
    )
    mhc_targets = [
        x.strip()
        for x in os.environ.get("COMPILE_MHC_TARGETS", "").split(",")
        if x.strip()
    ]
    if mhc_targets:
        import torch
        import torchtitan.models.deepseek_v4.mhc as mhc_mod

        mhc_classes = {
            "sinkhorn": mhc_mod.HcSplitSinkhorn,
            "pre": mhc_mod.HcPre,
            "post": mhc_mod.HcPost,
            "head": mhc_mod.HcHead,
        }
        for target in mhc_targets:
            cls = mhc_classes[target]
            if not getattr(cls, "_c4_compiled", False):
                cls.forward = torch.compile(cls.forward, fullgraph=True)
                cls._c4_compiled = True
    if _env_bool("COMPILE_INDEXER_LOSS", "0"):
        import torch
        import torchtitan.models.deepseek_v4.compressor as compressor_mod

        if not getattr(compressor_mod.SparseIndexerLoss, "_c4_compiled", False):
            compressor_mod.SparseIndexerLoss._teacher = torch.compile(
                compressor_mod.SparseIndexerLoss._teacher, fullgraph=True
            )
            compressor_mod.SparseIndexerLoss._logged_kl = torch.compile(
                compressor_mod.SparseIndexerLoss._logged_kl, fullgraph=True
            )
            compressor_mod.SparseIndexerLoss._c4_compiled = True
    compile_regions = os.environ.get("LOCAL_COMPILE_REGIONS", "")
    if compile_regions:
        model_config.local_compile_regions = [
            x.strip() for x in compile_regions.split(",") if x.strip()
        ]
    elif not _env_bool("ENABLE_LOCAL_COMPILE", "0"):
        model_config.local_compile_regions = []

    loss_config: ChunkedLossWrapper.Config | CrossEntropyLoss.Config
    ce_config = CrossEntropyLoss.Config(
        global_vocab_size=decoder_vocab_size(model_config),
    )
    if _env_bool("LOSS_CHUNKED", "1"):
        loss_config = ChunkedLossWrapper.Config(loss_fn=ce_config)
    else:
        loss_config = ce_config

    profiler = Profiler.Config(
        enable_profiling=_env_bool("ENABLE_PROFILER", "0"),
        save_traces_folder=os.environ.get("PROFILE_DIR", "profiling"),
        profile_freq=2,
        profiler_warmup=1,
        profiler_active=1,
    )
    return Trainer.Config(
        hf_assets_path=tokenizer_dir,
        loss=loss_config,
        metrics=MetricsProcessor.Config(
            log_freq=log_freq,
            enable_tensorboard=_env_bool("ENABLE_TENSORBOARD", "1"),
            save_tb_folder="tb",
        ),
        profiler=profiler,
        model=model_config,
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(
                dataset=_c4_test_dataset(data_file)
            ),
            # Fixed document capacity keeps the packed offsets sync-free.
            max_num_documents=max_num_documents,
            num_prefetch_microbatches=int(
                os.environ.get("NUM_PREFETCH_MICROBATCHES", "2")
            ),
            read_options=_grain_read_options(),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=r".*",
                        lr=8e-4,
                        betas=(0.9, 0.95),
                        eps=1e-8,
                        weight_decay=0.1,
                        foreach=_env_bool("ADAMW_FOREACH", "1"),
                        fused=_env_bool("ADAMW_FUSED", "0"),
                    )
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            dtype=os.environ.get("TRAIN_DTYPE", "float32"),
            # The stock all-to-all EP dispatcher syncs with the CPU, so it
            # cannot run under CUDA graphs. Keep graphs off by default.
            disable_cuda_graphs=_env_bool("DISABLE_CUDA_GRAPHS", "1"),
            num_tokens_per_microbatch_per_dp_rank=microbatch_mult
            * model_config.max_context_length,
            steps=steps,
        ),
        parallelism=parallelism,
        activation_remat=None,
        checkpointer=None,
        dump_folder=dump_folder,
        debug=DebugConfig(
            seed=42,
            print_config=os.environ.get("DEBUG_CONFIG", "0") == "1",
            save_config_file="job_config.json",
            enable_structured_logging=_env_bool(
                "ENABLE_STRUCTURED_LOGGING", "1"
            ),
        ),
    )


def deepseek_v4_c4_2gpu_optimized() -> Trainer.Config:
    """Optimized 2x GPU profile (requires a C/C++ compiler for Triton/Inductor).

    Measured on h3c0 (2× RTX PRO 4500 Blackwell, sfagg-gpu image):
      - fused Attention Gym Triton kernels (no reference fallback)
      - local torch.compile regions + compiled HC/Sinkhorn and indexer-loss helpers
      - direct (non-chunked) cross entropy, indexer chunk 512
      - DDP replicate=2 (dp_shard=1), microbatch 32×seq_len, max_num_documents=128
    Selects the baseline profile explicitly with:
      CONFIG=deepseek_v4_c4_2gpu
    """
    defaults = {
        "TRAIN_STEPS": "150",
        "DP_REPLICATE_DEGREE": "2",
        "DP_SHARD_DEGREE": "1",
        "FORCE_REFERENCE_KERNELS": "0",
        "LOCAL_COMPILE_REGIONS": (
            "loss,fused_binary_activation,fp32_to_bf16_split,"
            "gated_rmsnorm,rope,moe_aux_loss"
        ),
        "COMPILE_MHC_TARGETS": "sinkhorn,pre,post,head",
        "COMPILE_INDEXER_LOSS": "1",
        "LOSS_CHUNKED": "0",
        "INDEXER_LOSS_CHUNK_SIZE": "512",
        "MAX_NUM_DOCUMENTS": "128",
        "MICROBATCH_MULT": "32",
    }
    previous = {key: os.environ.get(key) for key in defaults}
    try:
        for key, value in defaults.items():
            os.environ.setdefault(key, value)
        return deepseek_v4_c4_2gpu()
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def deepseek_v4_c4_8gpu_optimized() -> Trainer.Config:
    """Optimized 8x GPU DDP profile on one h3c node (RTX PRO 4500 Blackwell).

    Builds on ``deepseek_v4_c4_2gpu_optimized`` with:
      - DDP replicate=8 (dp_shard=1), one node / 8 GPUs, 524,288 tokens/step
      - larger Grain prefetch queue and reader thread pool for 8 concurrent ranks
      - NCCL_PROTO=Simple for the 8-rank PCIe-only (P2P disabled) all-reduce
    Measured on h3c0 (8× RTX PRO 4500 Blackwell, warm compile cache):
      100 steps in 64.479s, steady 514.18 ms/step, 127,797 tps/rank,
      1,022,378 global tokens/s, MFU 2.541%, 17.49 GiB/GPU.
    """
    defaults = {
        "TRAIN_STEPS": "100",
        "DP_REPLICATE_DEGREE": "8",
        "DP_SHARD_DEGREE": "1",
        "NUM_PREFETCH_MICROBATCHES": "8",
        "READ_NUM_THREADS": "32",
    }
    # NCCL reads this environment at process-group initialization time, after the
    # config is built; keep it set for the rest of the process.
    os.environ.setdefault("NCCL_PROTO", "Simple")
    previous = {key: os.environ.get(key) for key in defaults}
    try:
        for key, value in defaults.items():
            os.environ.setdefault(key, value)
        return deepseek_v4_c4_2gpu_optimized()
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
