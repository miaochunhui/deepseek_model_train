# 性能瓶颈分析与效率优化（2026-12-24）

环境：h3c GPU 集群 `h3c0`，2× NVIDIA RTX PRO 4500 Blackwell，驱动 595.84 / CUDA 13.2，镜像 `docker.io/library/sfagg-gpu:20261118v6`（Python 3.12.3、gcc/g++、Python 开发头），`torch==2.15.0+cu132`、`torchtitan==0.4.0`。

## 1. 瓶颈定位（原始 baseline：`deepseek_v4_c4_2gpu`）

原始 150 步训练记录：step 约 369–371ms，44040 tps/rank（全局约 81.4k tokens/s），MFU 0.89%，显存 9.77 GiB；structured log 每步耗时拆分：

| 阶段 | 平均耗时 |
| --- | ---: |
| forward_backward | 341.18 ms |
| optim_step | 5.68 ms |
| collect_dist_metrics | 8.67 ms |
| fetching_batch | 6.42 ms |
| preprocess_inputs | 1.85 ms |
| step_end | 370.83 ms |

`profile_pre_opt_mb8.txt`（融合 attention 后的 mb8 采样）显示每个 microbatch 有 **7303 个 kernel**，kernel 总时长 190.63ms：aten elementwise 67.40ms（5201 个，其中大量来自 `HcSplitSinkhorn` 20 轮迭代 × 8 个模块的 sum/div 与 `SparseIndexerLoss._teacher` chunk 循环）、NCCL 52.07ms（28 个 AllGather/ReduceScatter/AllReduce）、aten index/gather 23.71ms、aten reduce 17.13ms、cutlass 13.92ms。根因：

1. devbox 镜像无 C 编译器且 SM120 不在 Attention Gym CuTe 的 SM100/103 支持列表 → 被迫使用纯 PyTorch reference attention/indexer（大中间张量、9.77 GiB、~2× 慢）。
2. eager 模式 + 小模型（4 层 dim=256）：Python/内核发射开销主导；`HcSplitSinkhorn` 的 20 次 Sinkhorn 循环（8 模块）与 indexer-loss 的 128-chunk 循环产生数千个微小 kernel。
3. 默认 FSDP2 (`dp_shard=2`) 每层 AllGather/ReduceScatter 约 50ms NCCL kernel 时长；默认 microbatch 8×seq_len（16k tokens/rank）不足以摊薄开销。
4. ChunkedLossWrapper 额外切 8 段；TensorBoard/structured logging 每步约 1–3% 开销。

## 2. 优化项与逐步效果（steady step，跳过编译/warmup）

| 变体 | 说明 | step ms | tps/rank | MFU | 显存 GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| `baseline_ref` | reference attention + eager + FSDP2 + mb8 | 370.8 | 44,396 | 0.88% | 9.77 |
| `fused_triton` | 切 sfagg 镜像，`FORCE_REFERENCE_KERNELS=0` 用 Triton gather attention | 225.6 | 73,315 | 1.46% | 6.20 |
| `fused_loss_direct` | `LOSS_CHUNKED=0` 直接 CE | 215.6 | 76,839 | 1.53% | 5.14 |
| `fused_mb16` | `MICROBATCH_MULT=16`（32k tokens/rank） | 394.2 | 83,362 | 1.66% | 10.47 |
| `compile_all_regions` | `LOCAL_COMPILE_REGIONS=loss,fused_binary_activation,fp32_to_bf16_split,gated_rmsnorm,rope,moe_aux_loss` | 386.0 | 85,117 | 1.69% | 10.83 |
| `chunk512_cmhc_all` | `INDEXER_LOSS_CHUNK_SIZE=512` + `COMPILE_MHC_TARGETS=sinkhorn,pre,post,head` | 287.0 | 115,141 | 2.29% | 8.84 |
| `compile_indexer` | 加 `COMPILE_INDEXER_LOSS=1`（编译 SparseIndexerLoss._teacher/_logged_kl） | 271.8 | 121,216 | 2.41% | 8.83 |
| `best_mb32_md128`（FSDP2） | `MICROBATCH_MULT=32`、`MAX_NUM_DOCUMENTS=128` | 488.0 | 134,585 | 2.68% | 17.50 |
| `ddp_best_mb32`（DDP） | `DP_REPLICATE_DEGREE=2`、`DP_SHARD_DEGREE=1` | 479.0 | 137,112 | 2.73% | 17.49 |
| **最终 `optimized_100_1min`** | 上述最优组合，日志/TB 保持开启 | 490.6 | **133,948** | **2.66%** | 17.49 |

其他试验：`TRAIN_DTYPE=bfloat16`（245.6ms）比 float32 慢；`EP_DEGREE=2`（237.6ms）比 EP1 慢；`FSDP_RESHARD=never`（237.4ms）比 always 慢；`ADAMW_FUSED=1` 无明显收益；关闭日志/TB 仅约 1–3%；`MICROBATCH_MULT=48` 显存 26.2GiB 且 tps 略低于 mb32；CUDA graph capture 在 `torch._grouped_mm` 因 CPU tensor copy 需要 pinned memory 失败，未启用。

## 3. 最终结果（`deepseek_v4_c4_2gpu_optimized`）

- 配置：编译型镜像 sfagg-gpu、Triton fused attention、6 个 local compile region、编译 MHC/Sinkhorn 与 indexer-loss、直接 CE、indexer chunk=512、DDP replicate=2、mb32、max_docs=128。
- `optimized_100_1min.log`：100 步、训练窗口（`Training starts at step 1`→`Training completed`，含首步约 11s 编译）**61.576s**；稳定步速 **490.56ms**，**133,948 tps/rank**（全局约 267.9k tokens/s steady），**8.31 TFLOPs**，**MFU 2.663%**，显存 17.49GiB；loss 8.08674 → 2.44130。
- `optimized_150.log`：150 步、训练窗口 85.661s；稳定步速 489.2ms、134,337 tps/rank、MFU 2.671%；loss 8.08674 → 2.26689。
- 相对 baseline：steady tps **×3.04**，MFU 0.89%→2.66%（**×3.0**）；每 1k token 显存从 0.596GiB 降到 0.267GiB（**-55%**）；1 分钟训练窗口处理的 token 数从 4.92M 提升到 13.11M（**×2.62**，含编译预热）；150 步同窗口 token 吞吐 ×2.82。

## 4. 剩余瓶颈与边界

- NCCL 通信约 50ms/步（该容器/驱动下 P2P/CUMEM 初始化挂起，需 `NCCL_P2P_DISABLE=1`；DDP 已比 FSDP2 略快但仍受单机通信影响）。
- 融合后 attention gather 仍约 42ms GPU kernel；其余 elementwise/copy/index 等 eager 算子约 70ms。
- 首次运行需编译（约 11s 首步），长训可摊薄；全模型 torch.compile/GraphTrainer 与 CUDA graph 尚未打通。
- 本结果为 DeepSeek-V4 `debugmodel` 2×GPU 冒烟优化，不代表生产规模模型/NPU 结果；`deepseek_v4_c4_2gpu` baseline 配置仍保留用于复现旧证据。
