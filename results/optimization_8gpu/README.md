# 8×GPU 单节点 h3c 测试与瓶颈分析（2026-12-24）

## 1. 硬件与环境

- **节点**：h3c K8s `h3c0`（H3C UniServer R5300 G6），Pod `gpu-batch/deepseek-perf-8gpu`。
- **GPU**：**8× NVIDIA RTX PRO 4500 Blackwell**（Blackwell sm_120 / compute capability 12.0），官方规格 32 GB GDDR7 ECC/卡、896 GB/s、200 W；本机 `nvidia-smi` 显示 32623 MiB/卡、最高 SM 3090 MHz、显存 14001 MHz；整节点 240 逻辑 CPU、约 125 GiB 内存。
- **互联**：PCIe 5.0 x16，**无 NVLink**；`nvidia-smi topo -m` 全部为 PXB/PIX，8 卡均在 NUMA 0。
- **软件**：驱动 595.84 / CUDA 13.2；镜像 `docker.io/library/sfagg-gpu:20261118v6`；`torch 2.15.0+cu132`、TorchTitan 0.4.0、`tokenizers 0.23.2`。
- **NCCL**：该容器/驱动组合下默认 P2P/CUMEM 初始化挂起（测试了 `NCCL_DMABUF_ENABLE=0`、`NCCL_CUMEM_ENABLE=0` 仍挂起），必须 `NCCL_P2P_DISABLE=1`；8 rank 经 PCIe/SHM 实测 42 MB allreduce 约 15.8 ms（2.6 GB/s）。

## 2. 最终 1 分钟结果（`deepseek_v4_c4_8gpu_optimized`）

配方：DDP `dp_replicate=8, dp_shard=1, ep=1`；`microbatch_mult=32 × seq_len=2048` → **524,288 global tokens/step**（65,536 tokens/rank/step）；`max_num_documents=128`；fused Triton attention；6 个 local compile region；编译 MHC/Sinkhorn 与 indexer-loss；直接 CE；indexer chunk=512；prefetch=8、read threads=32；`NCCL_PROTO=Simple`（实测与自动协议差异在噪声内）。

命令（Pod 内，缓存已预热）：

```bash
cd /work/repo
NGPU=8 CONFIG=deepseek_v4_c4_8gpu_optimized TRAIN_STEPS=100 LOG_FREQ=1 \
  bash scripts/run_train_8gpu.sh > /work/bench/gpu8_final_100.log 2>&1
```

| 指标 | 8×GPU 最终结果（`gpu8_final_100`） |
| --- | --- |
| 训练步数 / 单步 tokens | 100 步 / 524,288 global tokens/step |
| 训练窗口 | **64.479 s**（`15:19:53.550` → `15:20:58.029`，含首步约 11.6 s 编译） |
| 进程总 token（100 步） | 52,428,800 |
| 1 分钟窗口全局吞吐 | **813,116 tokens/s** |
| 稳态 step（97 步） | 均值 **514.18 ms**（中位 513 ms，min 485 / max 563 ms） |
| 稳态 tps/rank | **127,797.2**（全局 1,022,378 tokens/s） |
| TFLOPs / MFU | 7.929 / **2.541%** |
| 显存 | 17.49 GiB/卡（55.75%） |
| loss / grad_norm | 8.0845 → **2.43796**；末步 grad_norm 0.1778 |
| 退出码 | 0 |

证据：`gpu8_final_100.log`、`structured_logs_rank0.jsonl`、`job_config.json`、`summary.json`。

> 冷启动说明：首次 8 rank 空缓存运行（`gpu8_ddp_mb32`，8 步）首步编译约 184 s（8 进程并发编译 Triton/Inductor 竞争）；预热共享缓存后首步约 11.6 s。实际提交新 Job 时首次运行需计入该冷启动时间。

## 3. 与 2×GPU 优化的对比

| 指标 | 2×GPU 优化（`optimized_100_1min`） | 8×GPU 最终（`gpu8_final_100`） | 8 GPU / 2 GPU |
| --- | ---: | ---: | ---: |
| 单步 global tokens | 131,072 | 524,288 | ×4 |
| 训练窗口 | 61.576 s | 64.479 s | — |
| 窗口 global tokens/s | 212,862 | **813,116** | **×3.82** |
| 稳态 tps/rank | 133,948 | 127,797 | ×0.954 |
| 稳态全局 tokens/s | 267,896 | **1,022,378** | **×3.82** |
| 稳态 step | 490.56 ms | 514.18 ms | ×1.048 |
| MFU | 2.663% | 2.541% | ×0.954 |
| 显存/卡 | 17.49 GiB | 17.49 GiB | 1.0 |

8 卡相对 2 卡全局吞吐 **×3.82**，相对理想线性 4× 的 scaling 效率 **95.5%**；代价是单卡吞吐 -4.6%，主要来自 8 路 PCIe 无 NVLink、P2P 禁用后的 allreduce/sync 开销。总显存约 8×17.49 ≈ 140 GiB。

## 4. 8 卡瓶颈定位

### 4.1 结构化阶段耗时（稳态均值，97 步）

| 阶段 | 耗时 |
| --- | ---: |
| fetching_batch | 16.59 ms（中位 12.8 ms，偶发 100+ ms 尖峰） |
| preprocess_inputs | 2.26 ms |
| forward_backward | **395.48 ms** |
| optim_step | 5.80 ms |
| collect_dist_metrics | 44.57 ms（含标量集合通信/同步等待） |
| step_end | 514.05 ms |

8 个 rank 的稳态中位数几乎一致：`forward_backward` 387.7–395.1 ms、`collect_dist_metrics` 41.0–47.0 ms、`step` 510.2–510.3 ms，**不存在单个慢 rank**。

### 4.2 GPU kernel profile（rank0，iteration 4 稳态）

`torch.profiler` trace 解析（`profile8_iter4_rank0.txt`）：

- **GPU kernel 总时长 441.73 ms / 3,649 个 kernel**（step 墙钟 514 ms，约 72 ms 为 CPU 发射/同步/数据/日志间隙）。
- 分组：
  - `aten_index` **108.08 ms**（n=54）：主要是 attention gather：`_gather_attn_bwd_dq` 25.45 ms、`_gather_attn_fwd_tma` 24.96 ms、`_gather_attn_bwd_dsparse_kv` 20.45 ms、`_gather_attn_bwd_dlocal_kv_tma` 13.56 ms；另 `indexing_backward` 16.71 ms。
  - `aten_elementwise` **99.48 ms**（n=841）：小算子/编译区域外的逐元素 kernel（direct_copy 21 ms、BinaryFunctor 16.8 ms、add 14.2 ms 等）。
  - `cutlass` **58.44 ms**（n=250）：Linear/GroupedLinear 的小/中 GEMM（cutlass_80 wmma/128x256/simt 等）。
  - `nccl` **57.38 ms**（n=14）：其中 11 次 `AllReduce_Sum_f32_RING_LL` 共 57.31 ms（8 路 PCIe/SHM allreduce；P2P 禁用）。
  - `triton` **53.57 ms**（n=1,879）：torch.compile 局部区域/Inductor kernel。
  - `aten_copy` **36.01 ms**（n=46）：`CatArrayBatchedCopy` 33.56 ms（attention KV/索引拼接）。
  - `aten_reduce` 10.57 ms；`gemm` 7.76 ms；`other` 8.66 ms；`softmax` 1.79 ms。

### 4.3 根因结论

1. **最大 GPU 开销是 attention 稀疏 gather/indexer 链路**（gather attention 4 个方向 kernel ≈84 ms + indexing_backward 16.7 ms + CatArrayBatchedCopy 33.6 ms ≈ **134 ms**，约 30% 的 GPU kernel 时间），不是 GEMM 算力。
2. **小模型 kernel 发射开销大**：每步 3,649 个 GPU kernel，其中 Triton 1,879 个、elementwise 841 个；`forward_backward` 之外仍有约 70 ms CPU/同步间隙。
3. **8 卡通信是 scaling 损失来源**：PCIe 无 NVLink 且本容器需禁 P2P，8 路 allreduce + 标量同步约 40–57 ms（约占 8–11%）。
4. **数据/日志不是主瓶颈**：fetch median 12.8 ms、preprocess 2.3 ms；关闭 TensorBoard 无收益（520.65 vs 518.41 ms，噪声内）。
5. **未启用 CUDA graph**：capture 仍被 `torch._grouped_mm` 的 CPU tensor copy（需 pinned memory）阻断；如要消除 ~70 ms 发射间隙，需要替换 `torch._grouped_mm` 或修复其 capture 支持。
6. **debugmodel 边界**：4 层、dim=256、4 experts 的 debugmodel 使 GEMM 尺寸小、attention gather/elementwise 占比高，不代表真实规模模型；本结论仅用于本 1 分钟冒烟基准。

## 5. 调优实验（含 DeepSeek 开源算子评估）

### 5.1 训练配置调参

| 变体（8 GPU） | 步数 | steady step ms | tps/rank | 说明 |
| --- | ---: | ---: | ---: | --- |
| `gpu8_ddp_mb32` | 8 | 531.8 | 123,653 | 首次冷启动后首批 steady（含预热波动） |
| `gpu8_100_1min` | 100 | 514.24 | 127,768 | 初始 8 卡优化配置（prefetch=2/threads=16/自动协议） |
| `g8_base20` | 20 | 518.41 | 126,824 | 20 步 A/B 基线 |
| `g8_pf8` | 20 | 514.59 | 127,763 | `NUM_PREFETCH_MICROBATCHES=8` |
| `g8_pf8_t32` | 20 | 512.59 | 128,204 | prefetch=8 + `READ_NUM_THREADS=32` |
| `g8_notb` | 20 | 520.65 | 126,146 | `ENABLE_TENSORBOARD=0`（无收益） |
| `g8_simple` | 8 | 521.4 | 126,057 | `NCCL_PROTO=Simple` |
| `g8_tree_simple` | 8 | 523.2 | 125,598 | `NCCL_ALGO=Tree NCCL_PROTO=Simple` |
| `g8_ring_ll` | 8 | 537.6 | 122,314 | 强制 `NCCL_PROTO=LL`（更慢） |
| `g8_combo20` | 20 | 511.94 | 128,356 | Simple + prefetch=8 + threads=32 |
| `gpu8_final_100` | 100 | **514.18** | **127,797** | 新配置 `deepseek_v4_c4_8gpu_optimized` |

结论：prefetch=8/thread32 把 `fetching_batch` 均值 18.35→16.59 ms（中位 12.8 ms），但因 step 已 GPU-bound，100 步端到端 514.24 vs 514.18 ms 属噪声；NCCL `Simple/Tree` 与自动协议接近，强制 `LL` 明显更慢；关闭 TensorBoard 无收益。**本阶段 8 卡相比 2 卡的真实收益来自并行扩展（全局 ×3.82），而非微调参数。**

### 5.2 DeepSeek GitHub 算子评估（详见 `deepseek_kernels/README.md`）

拉取并评估了 `deepseek-ai/DeepGEMM`（main `09e7d8e` + `nv_dev` `7292e7b`）、`FlashMLA`（`98cea92`）、`DeepEP`、`TileKernels`（`370fc7f` / PyPI 2.2.0）、`DeepSelect`：

- **DeepGEMM `nv_dev` 新增 SM120 支持**（`compute_120f/sm_120f`）：dense/grouped BF16/FP8/FP4、einsum、HC prenorm、dense/paged/sparse MQA；不含 Mega MoE/Gate/mHC。在 RTX PRO 4500 上实测：
  - dense BF16 训练形状：**1.05–1.16×** 于 PyTorch/cuBLAS；8192³ 143.8 TFLOPS vs 136.6 TFLOPS（1.05×）。
  - grouped BF16（4 experts、R=196608、K=256）：N=512 0.442 ms vs `torch._grouped_mm` 0.528 ms（**1.19×**）；N=256 基本持平（0.273 vs 0.271 ms）。
  - 集成限制：DeepGEMM 为 forward-only，grouped contiguous 要求每 expert 段按 32/64/128 对齐（TorchTitan 动态未对齐），且当前 step 的 cutlass 总占比仅 58 ms，理论可省仅个位数 ms（<1%），本轮未集成。
- **FlashMLA / DeepSelect**：仅编译 `sm_100a/sm_103a`，不支持 SM120。
- **DeepEP**：要求 NVLink + CUDA 13.1+ + NCCL 2.32.3；本节点无 NVLink 且 NCCL 2.30.7，不适用。
- **TileKernels（TileLang）**：官方要求 SM90/SM100，但 TileLang 0.1.16 可在本机 SM120 编译运行。实测（T=65536, mhc=4, dim=256, bf16）：
  - Sinkhorn fwd **0.034 ms**；pre_split_mixes+sinkhorn fwd **0.077 ms**。
  - HcPre fwd 0.694 ms vs TorchTitan ref 3.827 ms；但自建完整 autograd fwd+bwd 6.185 ms，反而慢于编译版 5.599 ms（backward 主要耗在 PyTorch fp32 prenorm grad 的 cast/matmul，见 `deepseek_kernels/bench_tilekernels_mhc_breakdown.py` 输出）。
  - HcPost fwd+bwd 1.054 ms vs 编译版 1.531 ms（每次省 ~0.48 ms，每步 8 次仅 ~0.7%）；且引入 `tilelang/tile-kernels` 依赖和冷启动 JIT 编译，本轮未集成。

## 6. 复现入口

- 配方：`recipes/c4_v4_gpu.py` 中 `deepseek_v4_c4_8gpu_optimized`（基于 `deepseek_v4_c4_2gpu_optimized`）。
- 启动脚本：`scripts/run_train_8gpu.sh`（默认 `NGPU=8`、`CONFIG=deepseek_v4_c4_8gpu_optimized`；需 `NCCL_P2P_DISABLE=1`，脚本已默认导出）。
- K8s：`k8s/pod-8gpu-optimized.yaml`（实际 8 GPU Pod）、`k8s/job-8gpu-1min.yaml` + `k8s/deploy-8gpu.sh`（从零复现）。
- 证据文件：`gpu8_final_100.log`、`gpu8_100_1min.log`、`gpu8_benchmarks.jsonl`、`profile8_iter4_rank0.txt`、`profile8_iter2_rank0.txt`、`structured_logs_rank0.jsonl`、`job_config.json`、`deepseek_kernels_bench.txt`、`deepseek_kernels/`。
- 上游算子仓库来源与构建说明：`deepseek_kernels/README.md`。
