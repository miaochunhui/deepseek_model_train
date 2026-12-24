# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted for the deepseek_model_train 2x GPU C4 smoke test.
"""DeepSeek-V4 debugmodel recipe on 2 GPUs with the C4 test set.

Upstream TorchTitan 0.4.0 (the version pinned by CANN/torchtitan-npu) runs on
CUDA here. The model/data/parallelism layout follows the upstream
``torchtitan_recipes.tests.models.deepseek_v4.deepseek_v4_debugmodel`` recipe,
using the ``tests/assets/c4_test/data.json`` and DeepSeek-V3 tokenizer assets
pulled from CANN/torchtitan-npu.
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
from torchtitan.trainer import Trainer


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


def _force_reference_attn_kernels() -> None:
    """Use Attention Gym's eager reference kernels for the compiler-less smoke image.

    The devbox image has no C/C++ compiler, so Attention Gym cannot JIT-compile
    its Triton kernels; the RTX PRO 4500 Blackwell (SM120) is also outside the
    CuTe backend's SM100/SM103 support list. Force the pure-PyTorch reference
    implementation so the 1-minute smoke run does not depend on Triton build.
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
    """2x NVIDIA GPU FSDP2/EP smoke training on the 2000-row C4 test set.

    Environment overrides are only for cluster/run tuning:
      TRAIN_STEPS, SEQ_LEN, EP_DEGREE, C4_DATA_FILE, TOKENIZER_DIR,
      DUMP_FOLDER, LOG_FREQ.
    """
    steps = int(os.environ.get("TRAIN_STEPS", "20"))
    seq_len = int(os.environ.get("SEQ_LEN", str(DEFAULT_DEBUG_MODEL_SEQ_LEN)))
    ep_degree = int(os.environ.get("EP_DEGREE", "1"))
    dp_shard_degree = int(os.environ.get("DP_SHARD_DEGREE", "2"))
    data_file = os.environ.get(
        "C4_DATA_FILE", os.path.join(os.getcwd(), "data/c4_test/data.json")
    )
    tokenizer_dir = os.environ.get(
        "TOKENIZER_DIR", os.path.join(os.getcwd(), "assets/deepseek_v3")
    )
    dump_folder = os.environ.get("DUMP_FOLDER", os.path.join(os.getcwd(), "outputs"))
    log_freq = int(os.environ.get("LOG_FREQ", "1"))
    if os.environ.get("FORCE_REFERENCE_KERNELS", "1") == "1":
        _force_reference_attn_kernels()
    if os.environ.get("PATCH_DTENSOR_INIT", "1") == "1":
        _patch_dtensor_param_init()

    parallelism = ParallelismConfig(
        data_parallel_shard_degree=dp_shard_degree,
        expert_parallel_degree=ep_degree,
        fsdp_reshard_after_forward="always",
    )
    model_config = build_model_config(
        "debugmodel", seq_len=seq_len, parallelism=parallelism
    )
    # Keep the smoke run eager: no torch.compile/Triton build in this image.
    model_config.local_compile_regions = []
    return Trainer.Config(
        hf_assets_path=tokenizer_dir,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_config),
            ),
        ),
        metrics=MetricsProcessor.Config(
            log_freq=log_freq,
            enable_tensorboard=True,
            save_tb_folder="tb",
        ),
        model=model_config,
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(
                dataset=_c4_test_dataset(data_file)
            ),
            # Fixed document capacity keeps the packed offsets sync-free.
            max_num_documents=64,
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
                        foreach=True,
                        fused=False,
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
            # The stock all-to-all EP dispatcher syncs with the CPU, so it
            # cannot run under CUDA graphs. Keep graphs off for the smoke run.
            disable_cuda_graphs=True,
            num_tokens_per_microbatch_per_dp_rank=8 * model_config.max_context_length,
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
        ),
    )
