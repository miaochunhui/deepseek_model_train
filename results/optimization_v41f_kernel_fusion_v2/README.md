# DeepSeek-V4.1-Flash base40_v32k：全量遗留项闭合与 SM120 物理上限内核优化（2026-12-27）

## 1. 总结与核心数据

本轮在完全固定的 `base40_v32k` 模型（总参数 99,867,024，活跃参数 44,292,496，词表 32,768，完整 40 层拓扑）、相同 C4 数据集、相同 AdamW 优化器与恒定学习率（`LR_WARMUP_STEPS=2`、`LR_DECAY_RATIO=0`、`seed=42`）上，先逐一完成了上一轮全部 4 项遗留问题（真分组 BF16 MoE、Indexer 融合、40 层整块编译与 GraphTrainer 实测），再结合硬件第一性原理（Speed of Light，简称 SOL，即算法理论最小物理耗时除以实测设备耗时的百分比）与 Kineto 时间线剖析，对 mHC 反向、Tensor Core 在线 Top-K Indexer、MoE 数据流、SM120 稀疏注意力反向与优化器图捕获做了第二轮重写。

**固定 `base40_v32k` 模型 8×RTX PRO 4500 演进总表**：

| 阶段 | 批次与日志频率 | 1 分钟窗口步数与时长 | 稳态单步中位耗时 | 稳态吞吐（单卡 / 全局 tps） | 活跃算力（TFLOPs/卡，占 144TF） | 峰值显存 | 1 分钟末 loss（最低） | 48 步 loss 最大相对差 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 基线 reference/eager（`8adc821`） | MB=1，LF=1 | 40 步 / 62.114 s | 1,201.46 ms | 1,704.6 / 13,637 | 0.453（0.31%） | 9.93 GiB | 2.85308（2.77077） | 参考（MB=1） |
| v8 局部编译最优（`8adc821`） | MB=4，LF=1 | 48 步 / 62.636 s | 799.55 ms | 10,245.8 / 81,966 | 2.723（1.89%） | 12.81 GiB | 2.76429（2.75950） | 参考（MB=4） |
| v9 融合 + 稠密 MoE + 图捕获（`093c933`） | MB=4，LF=1 | 93 步 / 60.619 s | 384.18 ms | 21,323.3 / 170,587 | 5.667（3.93%） | 11.19 GiB | 2.72976（2.70461） | 0.364%（43.65 s） |
| 第一轮：真分组 DG + Indexer v1 | MB=4，LF=1 | 8 步剖析 | 216.00 ms | 37,925.9 / 303,407 | 10.078（7.00%） | 8.70 GiB | — | 8 步 ≤0.01% |
| **本轮公平 1 分钟主方案（DKA v2）** | **MB=4，LF=1** | **264 步 / 60.477 s** | **136.40 ms** | **60,057.8 / 480,462** | **15.961（11.08%）** | **8.45 GiB** | **2.23078（2.22107）** | **0.1534%（30.67 s）** |
| **本轮去日志同步稳态（DKA v2）** | **MB=4，LF=10** | 50 步 / 29.975 s | **113.29 ms** | **72,308.5 / 578,468** | **19.216（13.34%）** | **8.45 GiB** | — | 达 108 ms 通信下界 95.3% |
| **本轮大微批吞吐上限（固定模型）** | **MB=8 / 12，LF=10** | 20 步 | **186.11 / 275.87 ms** | **88,032 / 89,086（704k / 713k）** | **23.40 / 23.68（16.2% / 16.4%）** | **14.75 / 21.55 GiB** | — | 通信 100% 掩盖 |

- **公平对比结论**：在完全相同的 40 层 `base40_v32k` 模型、数据、优化器和恒定学习率下，1 分钟窗口从基线 40 步（loss 2.85308）提升到 **264 步（loss 2.23078，最低 2.22107）**，单步中位耗时较 v9 再加速 **2.82 倍**（384.18 → 136.40 ms）、较 v8 加速 **5.86 倍**，显存较 v8 降低 **34%**（12.81 → 8.45 GiB）；同 48 步严格轨迹对比的最大相对误差降至 **0.1534%**（最大绝对差 0.00625，平均绝对差 0.00120，step 48 为 2.76211 对比 2.76429），48 步总时长从 62.636 s 缩至 **30.665 s**。
- **彻底去除稠密 MoE 权宜方案**：已全面替换为真正稀疏的 DeepGEMM SM120 分组 BF16 矩阵乘与 O(N) 计数重排，不再计算未激活专家，算力口径完全回到真实 44.29M 活跃参数。

## 2. 硬件实测基线与 MB=4 物理瓶颈证明

通过设备属性查询、冷 L2 独立微基准与训练期 `nvidia-smi dmon` 遥测，得到本节点 8×RTX PRO 4500 Blackwell 的实测硬件基线（详见 `hardware_sol_rtx4500.json`）：

- **单卡规格**：82 个 SM、64 MiB L2 缓存、32 GiB GDDR7、单 SM 共享内存 100 KiB（单块上限 99 KiB）、每 SM 65,536 个 32 位寄存器、200 W 功耗上限；作为工作站系列 SM120，无消费级 RTX 50 系列的 FP32 累加吞吐减半限制（每 SM 每周期 1,024 次 BF16 FP32 累加乘加）。
- **实测可达上限**：256 MB 工作集下 GDDR7 纯读带宽 **736.7 GB/s**、1:1 读写拷贝带宽 **703.4 GB/s**（P2 显存运行频率 13,365 MHz）；8192³ cuBLAS BF16 稳态算力 **144.03 TFLOPS**（2,407 MHz 理论 202.11 TFLOPS，训练期实测频率 2,400–2,865 MHz，整卡功耗仅 32–101 W，不处于功耗或温度限频状态）。
- **8 卡通信物理下界**：受节点 PCIe 5.0 拓扑与容器 `NCCL_P2P_DISABLE=1` 限制，8 卡共享内存（SHM）200 MB BF16 AllReduce 实测下界为 **68.99 ms**（42 桶，busbw **5.07 GB/s**；1/4/8 桶与 Ring/Tree/Simple 协议均在 69.0–74.7 ms 区间，LL128 退化至 126 ms）。
- **最终时间线定量证明（`profile_dka_v2_rank0_trace.json.gz`）**：
  - 全步 GPU 跨度 **135.20 ms**，GPU 忙碌并集 **132.02 ms**（占 97.6%）。
  - **全部 40 层计算并集仅 86.44 ms**（前向约 33.7 ms + 反向计算约 48.0 ms + 优化器约 5.3 ms）。
  - NCCL 通信并集 **93.37 ms**（42 次 BF16 梯度 AllReduce 合计 75.20 ms，加上 `LOG_FREQ=1` 每步 2 次 `u64` 指标同步 16.78 ms），其中 47.79 ms 与反向重叠、**45.58 ms 完全暴露**。
  - **结论**：MB=4 下的反向阶段（48 ms 计算 vs 75.2 ms 梯度归约）已彻底转为 **通信受限**，梯度 AllReduce 达到实测物理下界 69.0 ms 的 **91.8%**；去掉每步 `u64` 指标同步后（`LOG_FREQ=10`），单步中位耗时 **113.29 ms**，已达到该硬件拓扑下 `前向 33.7 ms + 物理通信下界 69.0 ms + 优化器 5.3 ms = 108.0 ms` 下界的 **95.3%**。当微批增大至 **MB=8（14.75 GiB）与 MB=12（21.55 GiB）** 时，反向计算超过 69 ms 从而实现 100% 通信掩盖，单卡吞吐升至 **88,032–89,086 tps/rank（全局 712,685 tps，23.68 TFLOPs/卡）** 并趋于饱和（MB=8 与 MB=12 仅差 1.2%）。

## 3. 原 4 项遗留问题与第二轮内核优化明细

所有独立内核均按冷 L2（256 MB 冲刷）+ `AAAA BBBB` 交替分组计时、30 次重复性测试、CUDA Graph 捕获重放与前反向数值校验验收：

| 模块与文件 | 解决的问题与核心机制 | 冷 L2 `AAAA BBBB` 实测与加速 | 真实硬件 SOL 占比 | 精度、图捕获与重复性 |
| --- | --- | --- | --- | --- |
| **真分组 MoE v1** `recipes/v41_grouped_dg.py` | 替换 `torch._grouped_mm`（因内部未锁页拷贝不可图捕获）与稠密权宜方案；使用 DeepGEMM SM120 `m_grouped`/`k_grouped` psum + 设备端静态 padding | 单层 w13 1.736→0.531 ms（3.27×），w2 1.498→0.476 ms（3.14×） | — | y/dX 差 0，dW rel_l2 ≤2.8e-3；5 步 loss 最大差 6e-5；CG PASS |
| **MoE Mega 数据流** `recipes/v41_moe_mega.py` | O(N) 8 专家计数重排直接散射到 DeepGEMM 对齐布局，`w13 → SwiGLU → w2` 全程驻留对齐布局，消除 `topk(16384)` 排序、240 次 `index_copy_` 与 80 次 `searchsorted` | 单层 MoE 前反向 964.24→**211.34 us**（**4.56×**，40 层省 30.1 ms/步）；align=128 优于 64（227.6 us） | **39.1%@234TF** / **45.3%@202TF** / **63.5%@144TF** | 11/11 用例 PASS（rel_l2 ≤5.33e-3）；CG diff=0，30× diff=0 |
| **mHC 反向融合与寄存器 Sinkhorn** `recipes/v41_tile_mhc_opt.py` | 单核 `_hcpre_dx_dfn_apply_bwd` 合并 `x` 读取、`d_out_mul@hc_fn`、`addcmul`、`apply_mix_bwd` 与 BF16 写出，流量降 11×；`sinkhorn` M=4 全寄存器 20 迭代零 SMEM | HcPre 反向 418.24→**69.89 us**（**5.98×**），前向 72.64→**40.83 us**（1.78×），Sinkhorn 反向 38.79→**6.12 us**（6.33×）；80 次合计省 30.4 ms/步 | 反向 **81.0%**、前向 **86.3%**、`dx_apply` **96.4%**、`dfn` **88.3%**（703.4 GB/s 口径） | dx rel 1.87e-3，dfn 4.01e-4，Sinkhorn max ≤7.15e-7；CG diff=0，30× diff=0 |
| **Tensor Core 在线 Top-K Indexer** `recipes/v41_tile_indexer_tc.py` | 用 SM120 BF16 Tensor Core `tl.dot` 分块 + Triton 3.9 `tl.topk` 寄存器内在线 Top-32 替代标量点积与 134 MiB `scores_BLN` 写回及 `mbtopk`，同时单核计算候选块最大值与 `REINDEX` | step 等效前反向 86.43 ms（ref）→21.44 ms（v1）→**0.551 ms**（**38.9× v1 / 156.8× ref**）；REINDEX **14.4 us**（136.6×）；8 卡单步降 23.6 ms | 单长序列 **42.8%@144TF**（61.7 TF），REINDEX **67.2%@736.7 GB/s**（494.8 GB/s） | 12 组 FULL `idx_mism=0`，CG diff=0，30/30 逐位一致；8 卡 5 步 loss 差 ≤8.9e-4 |
| **SM120 稀疏注意力 + 优化器图捕获** `recipes/v41_attn_sm120.py` | 替换 `attn_gym` 含 93.75% 补零的 `tf32x3` 稀疏 KV 反向核，优化打包与 TMA `exp2` 路径；开启 `Optim.Config(enable_cuda_graph=True)` 与 `NUM_PREFETCH_MICROBATCHES=8` 消除 GIL 预取抖动 | 全反向 430.9→**130.0 us**（**3.31×**），端到端 650.0→**211.0 us**（**3.08×**，省 16.7 ms/步）；优化器图捕获零阻断 | 全反向 **24.9%**、`dq+dsparse` **32.8%**、L2 散射下界 **67.7%** | 10/10 PASS（dSK 误差 2.84e-3 优于原版 2.86e-3）；CG diff=0，30× diff=0 |
| **40 层整块编译加速** `scripts/patch_v41_block_compile.py` | 解决 `gather_attn` `cu_seqlens_k` 重复张量（`.view(-1)`）并把 `V41_ATTN_IMPL` 提到模块导入期，配合 EP=1 `fullgraph=True` 与 `TORCHINDUCTOR_COMPILE_THREADS=4` | 实测冷编译 **224.8 s**（chunk8192+t4，较 chunk512+t2 的 320.6 s 降 30%），暖编译 **66.1 s**；稳态 **336 ms**（较 v9 基线 383 ms 快 12.3%） | — | 5 步 loss 最大差 0.041（step2，Inductor 融合舍入），步骤 4–5 差 0.002–0.004；因本轮自定义融合内核 + 图捕获已达 136 ms，主方案不依赖整块编译 |
| **GraphTrainer 最小与外层图捕获配方** `recipes/c4_v41_graphtrainer.py` | 基于上游 `GraphTrainerDeepSeekV41Model.Config` 与 `to_graph_trainer_config`，验证 `attn_gym` 顶层 `impl="reference"` 分发、`return_aux` 在 `make_fx` 下纯容器语义与 `cu_seqlens` 零长尾段；跑通 FX 整步追踪（11 passes）及外层 CUDA Graph 捕获 | FX eager 稳态 **2.175 s**（trace 59.95 s + passes 50.48 s）；开启外层 CUDA Graph（`MOE_LINEAR=dense`）成功捕获并重放，稳态 **1.882 s**（提速 12%，默认 `grouped_mm` 捕获因 CPU 拷贝报错已复现记录） | — | 6 步 loss 与参考最大绝对差 **0.00116**（外层图）/ **0.00203**（eager）；因 `V41_ATTN_IMPL=reference` 限制，仅保留为可追踪整图路线，性能主方案采用自定义 SM120 融合栈 |

## 4. 复现命令与测试脚本

- **主方案（DKA v2 1 分钟公平对比，已实测 `rc=0`）**：
  ```bash
  bash scripts/run_train_v41_fused_8gpu.sh
  ```
  默认启用 `MHC_BACKEND=tile_opt MOE_LINEAR=mega TILE_INDEXER=tc ATTN_SM120=1 OPTIM_CUDA_GRAPH=1 NUM_PREFETCH_MICROBATCHES=8 DISABLE_CUDA_GRAPHS=0 TRAIN_STEPS=264 LOG_FREQ=1`；复现 48 步等价对比设 `TRAIN_STEPS=48`，复现去日志同步稳态设 `LOG_FREQ=10 TRAIN_STEPS=50`，复现大微批上限设 `MICROBATCH_MULT=8 LOG_FREQ=10 TRAIN_STEPS=20`。
- **可复用测试套件（仓库 `tests/` 目录）**：
  - `tests/test_mhc_opt.py`、`tests/test_indexer_tc.py`、`tests/test_moe_mega.py`、`tests/test_attn_optim.py`
  - `tests/test_grouped_dg.py`、`tests/test_tile_indexer.py`、`tests/test_block_compile.sh`、`tests/test_graphtrainer.sh`

## 5. 证据文件清单

- 汇总与对比：`hardware_sol_rtx4500.json`、`sweep_dka_v2.csv`、`dka_v2_equiv_48.json`
- 主方案 1 分钟与 48 步等价：`summary_dka_v2_1min_mb4.json`、`metrics_dka_v2_1min_mb4.csv`、`v41f_dka_v2_base40_8gpu_1min_264steps.log`、`structured_logs_rank0_dka_v2_1min.jsonl`、`job_config_dka_v2_1min.json`、`summary_dka_v2_equiv48.json`、`metrics_dka_v2_equiv48.csv`、`v41f_dka_v2_base40_8gpu_equiv_48steps.log`、`structured_logs_rank0_dka_v2_equiv48.jsonl`
- 稳态与大微批上限：`summary_dka_v2_log10_mb4.json`、`v41f_dka_v2_base40_8gpu_logfreq10_50steps.log`、`summary_dka_v2_mb8_log10.json`、`v41f_dka_v2_base40_8gpu_mb8_20steps.log`、`summary_dka_v2_mb12_log10.json`、`v41f_dka_v2_base40_8gpu_mb12_20steps.log`
- 剖析与遥测：`profile_dka_v2_rank0_trace.json.gz`、`dmon_dka_v2.txt`、`v41f_round1_dg_idx_8steps.log`
- 全部单元测试与专项验证：`verify_mhc_opt.log`、`verify_indexer_tc.log`、`verify_indexer_tc_8gpu_8steps.log`、`verify_moe_mega.log`、`verify_attn_sm120.log`、`verify_grouped_dg.log`、`verify_grouped_dg_8gpu_5steps.log`、`verify_indexer_v1.log`、`verify_blockcompile_*.log`、`verify_graphtrainer_*.log`
