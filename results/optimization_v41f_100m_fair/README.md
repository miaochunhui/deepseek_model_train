# DeepSeek-V4.1-Flash ~100M 固定模型公平对比：硬件优化降低 loss（2026-12-27）

## 1. 公平对比定义

上一轮 `results/optimization_v41f_100m_opt/` 为了冲硬件利用率，同时改了模型结构（4 层 dim1024）与词表（4096），因此 **loss 不能与 40 层/vocab 32768 的基线直接比较**。本轮固定模型、数据、词表和优化器/学习率 schedule，只做针对硬件的运行时优化，重新做 A/B：

- **固定模型**：`V41_VARIANT=base40_v32k`（原始 e3ee6a2 模型）：40 层完整 V4.1-Flash 压缩/索引复用拓扑，dim=256、4 heads/head_dim=64、q/o_lora=128、MoE 8 routed+1 shared（top_k=2）、vocab=32768；总参数 **99,867,024**，活跃 **44,292,496**；vision/Engram/MTP 关闭。
- **固定数据/词表**：`data/c4_test/data.json` + `assets/deepseek_v3` 测试 tokenizer，seed=42。
- **固定优化器与 LR schedule**：AdamW lr=8e-4，betas=(0.9,0.95)，wd=0.1；warmup=2 步，之后**恒定学习率**（`LR_DECAY_RATIO=0`），所有 run 的 `LOG_FREQ=1` 每步记录 loss/梯度/显存。这样 baseline 与优化 run 在相同 step 上使用完全相同的学习率，不受总步数影响。
- **对比口径**：8 GPU `dp_replicate=8 / dp_shard=1 / ep=1`，`NCCL_P2P_DISABLE=1`，约 1 分钟窗口（Training starts → Training completed，包含首步与末 2s 同步）。
- **优化只作用于运行时**：
  - `V41_ATTN_IMPL=fused`（attn-gym Triton gather_attn；baseline 保持 `reference`）；
  - `MIXED_PRECISION_REDUCE=bfloat16`（梯度 allreduce 减半，baseline 为 fp32）；
  - `COMPILE_HCPRE=1`、`COMPILE_HCPOST=1`（功能性全图编译 mHC）；
  - `COMPILE_INDEXER_LOSS=1` + `INDEXER_LOSS_CHUNK_SIZE=512`；
  - `LOCAL_COMPILE_REGIONS=loss,fused_binary_activation,fp32_to_bf16_split,gated_rmsnorm,rope,moe_aux_loss,moe_pre_w2_weighting,deepseek_v41_qkv_projection,deepseek_v41_final_collapse`；
  - 关键硬件批处理：`MICROBATCH_MULT` 从 1→4（`tokens/rank/step` 2048→8192，全局 16,384→65,536），同时显存控制在 12.81 GiB。

## 2. 结果

| 指标 | baseline（reference/eager，MB=1） | 优化·严格同 batch（MB=1） | 优化·硬件批处理（MB=4） |
| --- | ---: | ---: | ---: |
| 模型/词表/数据/LR schedule | 相同 | 相同 | 相同 |
| 步数 / 窗口 | 40 步 / **62.114 s** | 56 步 / **63.522 s** | 48 步 / **62.636 s** |
| 首步耗时 | 12.696 s | 21.511 s（编译/预热） | 21.739 s（编译/预热） |
| 单步 tokens/rank | 2,048（全局 16,384） | 2,048（全局 16,384） | 8,192（全局 65,536） |
| 总 tokens（全局） | 655,360 | 917,504 | **3,145,728（4.8×）** |
| 稳态 step 中位 / 均值 | 1201.46 / 1209.28 ms | **669.48 / 718.50 ms** | 799.55 / 814.00 ms |
| 稳态 tps/rank（中位，全局） | 1,704.6（13,637） | **3,059.1（24,473）** | **10,245.8（81,966）** |
| 稳态 TFLOPs/卡（中位） | 0.453 | 0.813（×1.79） | **2.723（×6.01）** |
| 占实测 143.8TF 峰值 | 0.32% | 0.57% | **1.89%** |
| 峰值显存/GPU | 9.93 GiB | **4.22 GiB（-57.5%）** | 12.81 GiB |
| loss（首→末） | 10.85378 → **2.85308** | 10.85375 → **2.76117** | 10.84556 → **2.76429** |
| 最低 loss（step） | 2.77077（38） | **2.72571（43）** | 2.75950（47） |
| 末步 grad_norm | 0.3582 | 0.3127 | 0.2589 |
| 稳态 forward_backward 中位 | 1,073.68 ms | 611.21 ms | 696.00 ms |
| 稳态 optim 中位 | 35.57 ms | 31.16 ms | 31.68 ms |

### 2.1 严格公平性验证（同 batch MB=1，逐 step loss 对齐）

baseline 与优化·MB=1 使用**完全相同的 batch、数据顺序、词表、模型、优化器与学习率 schedule**，仅变化硬件运行时。比对 40 个共同 step：

- 最大绝对 loss 差 **0.00705**，平均绝对差 **0.00258**，最大相对差 **0.2466%**（`loss_equivalence_mb1.json`）——来自 fused attention / bf16 梯度归约 / 编译重排的数值舍入，优化不改变训练轨迹；
- 相同 step40 的 loss：baseline 2.85308 vs 优化 2.85568（差 +0.0026）；
- 因此在相同 step/token 预算下 loss 等价；优化的收益是**同一步耗时从 1201 ms 降到 669 ms（×1.79）**，同一分钟窗口内完成 **56 步 vs 40 步**，末 loss **2.76117 vs 2.85308（-0.0919，-3.2%）**，最低 loss **2.72571 vs 2.77077（-0.0451）**。
- 注：优化窗口 63.522 s 比 baseline 62.114 s 多 1.4 s（首步编译/预热更长），但 loss 仍更低；即使按同等 62.1 s 训练时长截取（约 step55），优化 loss 仍约 2.76 vs 2.85。冷启动首次编译耗时约 90–157 s（8 rank 并行），正式运行依赖 `/work/inductor_cache`、`/work/triton_cache` 预热；这是当前编译路径的限制，不能算作约 1 分钟窗口内性能。

### 2.2 硬件批处理 MB=4

- 同一固定模型下，MB=4 将稳态单步吞吐推到 **10,245.8 tps/rank、81,966 global tokens/s、2.723 TFLOPs/卡**（baseline 的 **6.0×**），显存 12.81 GiB；
- 同一约 1 分钟窗口内处理 **3.15M global tokens（4.8× baseline）**，末 loss **2.76429**，比 baseline 低 **0.0888（-3.1%）**，最低 loss **2.75950**；
- 与优化·MB=1 相比：tokens/s 高 3.35×，但一分钟内优化器更新次数更少（48 vs 56），且固定 lr 未按 4× batch 缩放，因此末 loss 与 MB=1 优化相当（2.764 vs 2.761），样本效率（每 token 的 loss 下降）低于 MB=1。若面向更大 batch 调 lr（如 sqrt scaling）或更长训练窗口，MB=4 的额外吞吐才可能转化为更大的 loss 优势；本轮不做超参调优，保持严格同 LR 口径。

## 3. 硬件利用率与瓶颈（为什么仍未“打满”）

固定 40 层 dim=256 模型在 8×RTX PRO 4500 上仍有明显软件开销，MB=4 优化后 2.72 TF/卡仅为实测 143.8TF bf16 GEMM 峰值的 **1.89%**（baseline 0.32%）。这不是显存带宽或算力峰值打满，而是：

- Kineto profile（优化 MB=4，step4，`profile_opt_mb4_rank0_trace.json.gz`）：**30,914 个 GPU kernel/step**；`NCCL 91.1 ms`（50 个 allreduce，含梯度 bf16 同步）、`ATen elementwise 63.6 ms`（5,769 个 kernel）、`cutlass GEMM 48.5 ms`（2,604 个 kernel）、`Triton 局部编译 45.1 ms`（17,866 个 kernel）、`index/gather 32.1 ms`（455）、`other 23.4 ms`、`reduce 13.9 ms`、`SIMT fp32 GEMM 3.9 ms`；单步 CPU 发射/小 kernel 调度成为主瓶颈。
- 消融（`sweep_fair_summary.csv`）：
  - baseline reference/eager MB=1：1201 ms；
  - 仅 fused attention + bf16 reduce（无编译）MB=1：1058 ms（1.14×）；
  - 完整编译 MB=1：669 ms（1.79×），显存 9.93→4.22 GiB；
  - 仅 fused + bf16 reduce MB=4：约 1.51 s/step（19.66 GiB）；完整编译 MB=4：800 ms（12.81 GiB）；
  - MB=2 完整编译：675 ms（~6,071 tps/rank）；但 1 分钟窗口内更新步数少于 MB=1 优化，loss 不占优；
  - **MB=6** 出现病理级慢速（中位 6.90 s/step，非 2 的幂 shape/路径问题）；**MB=8** 第 2 步 OOM（step1 峰值 30.38 GiB）；MB=4 是当前最大稳定批。
- 尝试进一步“打满”的失败路径：
  - `COMPILE_MODE=reduce-overhead`（TorchInductor CUDA Graphs）失败：HcPre/HcPost 编译函数每步被调用 80 次，CUDAGraph 输出被后续调用覆盖；设置 `cudagraph_trees_generation_cloning=user_visible` 仍报错；
  - 整个 TransformerBlock `block_compile` 在 base40 上首次编译 >200 s（且大 shape 更久），无法用于 1 分钟实验；
  - `COMPILE_ATTN=1` 被 attn-gym `gather_attn` 的 `autograd.Function` 重复 tensor 输入阻断；
  - 若继续只做配置级优化，收益已接近饱和；进一步接近硬件上限需要：把 mHC/indexer/MoE/attention 小算子融合为少 kernel（或 CUDA Graph/GraphTrainer 支持这些动态路径）、整块编译/编译缓存大幅提速、以及 SM120 专用 GEMM；这些属于 kernel/编译器工程，且需在不改变数值轨迹的前提下验证。

## 4. 结论

- **公平口径下，硬件优化确实降低 loss**：固定模型/vocab/数据/LR schedule，严格同 batch（MB=1）验证优化前后 loss 轨迹对齐（最大相对差 0.25%），同 1 分钟窗口因 step 加速 1.79× 而多完成 16 步，末 loss 2.853→**2.761**、最低 2.771→**2.726**；同显存从 9.93→4.22 GiB。
- 硬件批处理 MB=4 在固定模型下达到 6.0× tokens/s、2.72 TF/卡（1.89% 实测峰值），同 1 分钟 loss 2.764（-3.1%）；但固定 lr 下其 loss 与 MB=1 优化相当，额外吞吐需配 lr/更长窗口才能转化为更多 loss 下降。
- 固定 40 层 dim256 模型在 eager/局部编译下 30,914 kernel/step 的发射开销限制了 SOL（1.89%），不能宣称“打满”RTX 4500；上一轮 23.5%–26.9% 峰值来自 4 层 dim1024/激活更多专家的结构改动，loss 不可比，二者应分开呈现。

## 5. 复现与证据

```bash
# Pod 内（venv=/work/venv，torchtitan-npu=/work/torchtitan-npu，已打 CUDA shim）
export TORCHTITAN_NPU_ROOT=/work/torchtitan-npu PYTHON_BIN=/work/venv/bin/python
# baseline（约 62s / 40 步）
FAIR_MODE=baseline bash scripts/run_train_v41_fair_8gpu.sh
# 优化·严格同 batch MB=1（约 63.5s / 56 步）
FAIR_MODE=opt_mb1 bash scripts/run_train_v41_fair_8gpu.sh
# 优化·硬件批处理 MB=4（约 62.6s / 48 步）
FAIR_MODE=opt_mb4 bash scripts/run_train_v41_fair_8gpu.sh
```

本地证据文件（本目录）：
- 原始日志：`v41f_fair_base_ref_mb1_40steps.log`、`v41f_fair_opt_compile_mb1_56steps.log`、`v41f_fair_opt_compile_mb4_48steps.log`
- 摘要/指标：`summary_base_ref_mb1.json`、`summary_opt_compile_mb1.json`、`summary_opt_compile_mb4.json`、`metrics_*.csv`
- 逐步结构化日志：`structured_logs_rank0_*.jsonl`；配置快照：`job_config_*.json`
- 同 batch loss 对齐：`loss_equivalence_mb1.json`
- MB=4 Kineto trace：`profile_opt_mb4_rank0_trace.json.gz`
- 扫参/失败路径：`sweep_fair_summary.csv`

## 6. 限制

- 本测试仍是 100M 随机初始化 C4 1 分钟冒烟，不加载官方 510GB 权重；结论是“固定模型下硬件运行时优化降低 loss / 提升利用率”，不代表 552B 模型精度。
- baseline 与优化窗口相差约 1.4s（首步编译/预热差异），已按同 step loss 对齐（最大相对差 0.25%）与同约 1 分钟末 loss 双口径检验；冷编译 90–157 s 另计。
- MB=4 改变了每次优化的 token 数；严格同 batch 的公平结论以 MB=1 行（loss 轨迹对齐 + 1.79× step 加速 + 末 loss 显著更低）为准，MB=4 作为硬件吞吐/利用率上限补充，并如实报告其固定 lr 下样本效率的代价。
- 硬件利用率仍仅 1.89% 实测峰值，未达到“打满”；原因与下一步（kernel 融合、CUDA Graph/GraphTrainer、整块编译加速、SM120 GEMM）见第 3 节。
