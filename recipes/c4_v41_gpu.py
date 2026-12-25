# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted for the DeepSeek-V4.1-Flash 100M pruned CUDA smoke test.
"""DeepSeek-V4.1-Flash pruned to ~100M parameters on CUDA (TorchTitan 0.4.0).

Uses the torchtitan-npu DeepSeek-V4.1 model implementation on a CUDA runtime
through a small compatibility shim (see scripts/patch_v41_cuda_runtime.py).
The model keeps the V4.1-Flash 40-layer KV/indexer reuse topology and CSA2 /
mHC / hierarchical indexer structure, while pruning dimensions, experts and
vocab to 99,867,024 parameters (vision=False, engram disabled).

Measured on h3c0 (8× RTX PRO 4500 Blackwell, DDP replicate=8, seq_len=2048):
  40 steps = 60.811s window, 16,384 global tokens/step, loss 10.85378 -> 2.94712,
  steady mean 1,734.8 tps/rank (late ~1,798, global ~13.9k tokens/s), 9.93 GiB/GPU.

Environment overrides follow the c4_v4_gpu.py conventions.
"""

from __future__ import annotations

import os
import sys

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

V41_100M_FLAVOR = "deepseek_v4_1_100m_text"
V41_100M_PARAMS = 99_867_024


def _v41_100m_config():
    """V4.1-Flash architecture pruned to 99.87M params (40 layers, vocab 32768)."""
    return _make_v41_config(
        dim=256,
        n_heads=4,
        head_dim=64,
        rope_head_dim=16,
        q_lora_rank=128,
        o_lora_rank=128,
        n_groups=4,
        index_n_heads=8,
        index_head_dim=32,
        index_topk=32,
        moe_inter_dim=256,
        candidate_topk_blocks=4,
        vision_dim=128,
        vision_heads=8,
        vision_inter_dim=256,
        max_seq_len=2048,
        n_layers=40,
        vocab_size=32768,
        window_size=128,
        norm_eps=1e-20,
        hc_mult=4,
        num_shared_experts=1,
        top_k=2,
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
        compress_ratios=V41_FULL_COMPRESS_RATIOS,
        kv_source_layers=V41_KV_SOURCE_LAYERS,
        index_source_layers=V41_FULL_INDEX_SOURCE_LAYERS,
        candidate_source_layer=V41_CANDIDATE_SOURCE_LAYER,
        num_experts=8,
        vision=False,
    )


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
        local_compile_regions=[],
    )
    alignment = compression_alignment(model_config.compress_ratios)
    loss_config = CrossEntropyLoss.Config(
        global_vocab_size=decoder_vocab_size(model_config),
    )
    profiler = Profiler.Config(
        enable_profiling=os.environ.get("ENABLE_PROFILER", "0") == "1",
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
        ),
        optim=Optim.Config(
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
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            dtype=os.environ.get("TRAIN_DTYPE", "float32"),
            disable_cuda_graphs=True,
            max_context_length=seq_len,
            num_tokens_per_microbatch_per_dp_rank=microbatch_mult * seq_len,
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
            enable_structured_logging=os.environ.get("ENABLE_STRUCTURED_LOGGING", "1") == "1",
        ),
    )
