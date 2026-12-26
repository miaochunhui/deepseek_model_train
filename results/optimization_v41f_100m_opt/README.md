# DeepSeek-V4.1-Flash ~100M 8×GPU 优化：贴近 RTX PRO 4500 硬件上限（2026-12-26）

## 1. 结论

在保留 DeepSeek-V4.1-Flash 架构核心（CSA2 稀疏注意力、分层 indexer/reindex、mHC 20 轮 Sinkhorn、MoE 路由 + shared expert、SparseIndexerLoss）并把参数量控制在 **约 100M** 的前提下，通过结构设计空间探索 + CUDA 运行配置优化，h3c0 单节点 8× RTX PRO 4500 Blackwell 的 1 分钟训练结果从基线 `e3ee6a2` 提升到：

| 指标 | 基线 `e3ee6a2`（40 层 base40_v32k） | 优化主配置（wide4_topk6） | 极限利用配置（wide4_topk8） |
| --- | ---: | ---: | ---: |
| 总参数 / 活跃参数 | 99.87M / 44.29M | **98.13M / 75.06M** | **98.13M / 93.94M** |
| 步数 / 窗口 | 40 步 / 60.811 s | **140 步 / 61.462 s** | **130 步 / 61.673 s** |
| 单步 tokens/rank | 2,048（MB=1） | **24,576（MB=12）** | 24,576（MB=12） |
| 窗口全局 tokens/s | 10,777 | **447,840（×41.6）** | 414,428（×38.5） |
| 稳态 step 中位 | 1,175 ms | **328.15 ms** | 357.53 ms |
| 稳态 tps/rank（中位/均值） | 1,734.8 | **74,892 / 71,701** | 68,738 / 65,994 |
| 稳态 TFLOPs/卡（中位/均值） | 0.508 / — | **33.73 / 32.29** | 38.74 / 37.20 |
| 占 RTX 4500 实测峰值 143.8TF | 0.35% | **23.46% / 22.46%** | **26.94% / 25.87%** |
| TorchTitan MFU（A100 312TF fallback） | 0.163% | 10.65%（末步打印，均值约 10.4%） | 12.15%（末步打印） |
| 峰值显存/GPU | 9.93 GiB | **22.50 GiB（71.7%）** | 27.70 GiB（88.3%） |
| loss / grad_norm | 10.85378 → 2.94712 | **8.86709 → 2.68132** | 8.86926 → 2.70437 |
| SparseIndexerLoss/mean | 0.001221 → 0.000963 | **0.001272 → 1.5e-5** | 0.001276 → 1.9e-5 |

- 主配置 `wide4_topk6` 保留官方 `num_experts_per_tok=6`（官方 E=384 / top_k=6；裁剪为 E=8 / top_k=6），显存余量充足（22.5/31.37 GiB），吞吐更高，推荐为最终配置。
- 极限配置 `wide4_topk8` 把 8 个 routed experts 全部激活（有效稠密路由），用 93.94M 活跃参数把单卡有效算力推到 **38.74 TFLOPS（实测 DeepGEMM 峰值的 26.94%，第三方 dense 202TF 的 19.2%）**；显存 88.3%，仅作硬件利用率上限压测。
- 原 40 层拓扑做纯运行时优化（`base40_v32k`、MB=4 + 编译/融合/混合精度归约）也从 1,734.8 → **10,960 tps/rank**（单步 1.175→0.747 s，吞吐 ×6.3，TFLOPs ×5.7，12.81 GiB），说明吞吐提升同时来自运行时优化与更宽/更少层的结构裁剪；后续把 4 层宽模型推高主要靠 MB=12 摊薄固定开销与激活更多专家。

> 重要口径：`loss` 不可直接横向对比。基线 40 步仅消耗 81,920 tokens/rank；主配置 140 步消耗 3,440,640 tokens/rank（42×），且 batch/lr schedule 不同。本表验证的是硬件吞吐/架构闭环，不是语言模型质量评测。

## 2. 最优配置（`wide4_topk6`）

### 2.1 模型结构

`recipes/c4_v41_gpu.py` 的 `V41_VARIANT=wide4_topk6`：

| 项 | 值 |
| --- | --- |
| 层数 / 压缩拓扑 | 4 层；`compress_ratios=(0,0)+(2,)*2`，kv_source `(2,)`，index_source `(2,)`，candidate_source 2 |
| dim / n_heads / head_dim | 1024 / 4 / 128 |
| q_lora / o_lora / n_groups | 128 / 128 / 4 |
| indexer | 8 heads × 32 dim，index_topk=32，candidate_topk_blocks=4 |
| MoE | 8 routed + 1 shared，**top_k=6**，moe_inter_dim=768，sqrtsoftplus，route_scale=1.5 |
| vocab / context | 4096（测试 tokenizer）/ max_seq_len 4096，训练 seq_len 2048 |
| mHC / 辅助损失 | hc_mult=4、20 轮 Sinkhorn；SparseIndexerLoss 开启 |
| 参数量 | **总 98,130,312（98.13M）/ 活跃 75,061,640（75.06M）** |
| 关闭项 | vision / Engram / MTP+DSpark |

`wide4_topk8` 仅将 `top_k` 改为 8（总参数相同 98,130,312，活跃 93,936,008）。

### 2.2 运行与优化开关

- GPU：8× RTX PRO 4500 Blackwell，`dp_replicate=8 / dp_shard=1 / ep=1`，`NCCL_P2P_DISABLE=1`（无 NVLink，PCIe）。
- Batch：`SEQ_LEN=2048`、`MICROBATCH_MULT=12` → **24,576 tokens/rank/step，196,608 global tokens/step**；`TRAIN_STEPS=140`（topk8 为 130）。
- 精度/优化器：`training.dtype=float32` + bf16 参数（`mixed_precision_param=bfloat16`），`MIXED_PRECISION_REDUCE=bfloat16`；fused AdamW，lr=8e-4，warmup=2，linear decay。
- Attention：`scripts/patch_v41_cuda_runtime.py` 将 CUDA 上的 `impl` 设为 `fused`（attn-gym Triton gather_attn），NPU/其他设备仍 reference。
- 编译/局部融合：
  - `COMPILE_HCPRE=1`：功能性 HcPre（prenorm + 线性 + Sinkhorn + collapse）`torch.compile(fullgraph=True)`，跨层共享图；
  - `COMPILE_HCPOST=1`：HcPost `torch.compile(fullgraph=True)`；
  - `COMPILE_INDEXER_LOSS=1` + `INDEXER_LOSS_CHUNK_SIZE=512`：编译 sparse indexer teacher/KL 并分块；
  - `LOCAL_COMPILE_REGIONS=loss,fused_binary_activation,fp32_to_bf16_split,gated_rmsnorm,rope,moe_aux_loss,moe_pre_w2_weighting,deepseek_v41_qkv_projection,deepseek_v41_final_collapse`；
  - `LOG_FREQ=10`：`collect_dist_metrics` 的跨 rank 指标规约约占单步 35 ms；每步打日志会损失约 9–10% 吞吐（见消融）。
- 数据：`/work/repo/data/c4_test/data.json` + `assets/deepseek_v3` 测试 tokenizer；`NUM_PREFETCH_MICROBATCHES`/`READ_NUM_THREADS` 调参无显著收益。

### 2.3 复现

```bash
# Pod 内（已由 scripts/patch_v41_cuda_runtime.py 打好 CUDA shim，venv 在 /work/venv）
export TORCHTITAN_NPU_ROOT=/work/torchtitan-npu PYTHON_BIN=/work/venv/bin/python
V41_VARIANT=wide4_topk6 TRAIN_STEPS=140 LOG_FREQ=10 \
  bash scripts/run_train_v41_opt_8gpu.sh
# 极限利用率配置
V41_VARIANT=wide4_topk8 TRAIN_STEPS=130 LOG_FREQ=10 \
  bash scripts/run_train_v41_opt_8gpu.sh
```

## 3. 结构探索与消融（详见 `sweep_summary.csv`）

所有行均为 8 GPU h3c0、`dp_replicate=8`、MB=12（除注明）、`LOG_FREQ=10` 稳态中位 step（步骤 3+，排除 collect 步；`step_ms` 由 structured logs 计算）：

| case | 结构/说明 | 总/活跃参数 | step 中位 | tps/rank | TFLOPs/卡 | 占 143.8TF | 显存 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `base40_v32k` 基线 | 40 层原裁剪，MB=1 | 99.87/44.29M | 1,175 ms | 1,735 | 0.508 | 0.35% | 9.93 GiB |
| `base40_v32k` 运行时优化 | 同上，MB=4+全部编译开关 | 99.87/44.29M | 747 ms | 10,960 | 2.913 | 2.03% | 12.81 GiB |
| `wide4` topk2 | 4 层 dim1024 inter768，top_k=2 | 98.13/37.31M | 297 ms | 82,686 | 18.51 | 12.87% | 21.1 GiB |
| `wide4` topk2（LOG_FREQ=1） | 每步打日志 | 98.13/37.31M | 326 ms | 75,330 | 16.87 | 11.73% | 21.1 GiB |
| `wide4_topk4` | top_k=4 | 98.13/56.19M | 336 ms | 73,228 | 24.69 | 17.17% | 26.49 GiB |
| `wide4_topk6`（无 moe_pre_w2） | top_k=6，未编译 W2 前 score 加权 | 98.13/75.06M | 363 ms | 67,683 | 30.48 | 21.20% | 27.49 GiB |
| `wide4_topk6` + `moe_pre_w2_weighting` | 30 步 | 98.13/75.06M | 334 ms | 73,500 | 33.10 | 23.02% | 22.50 GiB |
| `wide4_topk8` + `moe_pre_w2_weighting` | 30 步，全部 routed experts 激活 | 98.13/93.94M | 359 ms | 68,382 | 38.54 | 26.80% | 27.70 GiB |
| `wide4_E4_inter1424` | E=4 top_k=2，inter=1424 | 100.67/61.48M | 340 ms | 72,346 | 26.69 | 18.56% | 26.46 GiB |
| `wide6_topk4` | 6 层 dim1024 inter512 top_k=4 | 100.38/58.44M | 407 ms | 60,448 | 21.19 | 14.74% | 21.50 GiB |
| **`final_topk6`** | 140 步 1 分钟正式运行 | 98.13/75.06M | **328 ms** | **74,892** | **33.73** | **23.46%** | 22.50 GiB |
| **`final_topk8`** | 130 步 1 分钟正式运行 | 98.13/93.94M | **358 ms** | **68,738** | **38.74** | **26.94%** | 27.70 GiB |

关键观察与失败路径：
- **融合 attention**：CUDA `gather_attn` Triton 实现可运行且显存下降，但单步收益仅约 5–7%；它是基础，不足以把 eager 推到上限。
- **mHC / indexer-loss / 局部编译**：HcPre/HcPost 功能性全图编译与 `moe_pre_w2_weighting` 对宽模型收益最大；`moe_pre_w2_weighting` 使 topk6 单步 363→334 ms（+8%）且显存 27.5→22.5 GiB（避免 W2 前 fp32 score 加权临时张量）。
- **top_k 激活比例**：同样 98.13M 总参数下，topk2→topk4→topk6→topk8 使活跃参数 37.3→56.2→75.1→93.9M，单卡有效算力 18.5→24.7→33.1→38.5 TFLOPS（实测峰值占比 12.9%→17.2%→23.0%→26.8%），而 tokens/s 只下降约 17%。说明宽模型瓶颈在计算/发射而非显存带宽，增大活跃计算密度能更接近算力上限。
- **层数**：4 层 dim1024 优于 6 层 dim1024 / 16 层 dim512（每步 Python/发射固定开销随层数增加；4 层宽矩阵的 GEMM 占比更高）。
- **MB=12 是甜点**：MB=13/14 出现 step 3 秒级 `collect_dist_metrics` 停顿（13.1s / 2.6s）且显存 88–92%，MB=16 OOM；12 在所有 140 步运行中稳定 22.5 GiB。
- **`model.block_compile`（inductor 整块编译）**：4 层 wide4 单步编译 >300 s（首次 step1 超时），无法用于 1 分钟窗口；已放弃。
- **`COMPILE_ATTN=1`**：Dynamo 不支持 attn-gym `gather_attn` 的 `autograd.Function.apply` 重复 tensor 输入，失败；保持 `impl="fused"` 外部 Triton kernel。
- **`LOG_FREQ=10`**：避免每步 `collect_dist_metrics`（约 35 ms，10% 步骤开销），吞吐 +9.8%。
- **`MIXED_PRECISION_REDUCE=bfloat16`**：已启用（梯度 allreduce 减半带宽）；tiny 4-step 消融显示约 +5–10%，与波动同量级。
- **`NCCL_PROTO=Simple`**、**prefetch/threads**：无收益或噪声级；保留默认。

## 4. 1 分钟正式运行分解与瓶颈

### 4.1 阶段耗时（`structured_logs_rank0_topk6.jsonl`，steps 2–140）

| 阶段 | 中位耗时 | 占 step 中位（328 ms） |
| --- | ---: | ---: |
| 总 step（含日志 collect 步） | 328.15 ms（均值 342.76 ms，min 313.66，max 1566.70） | 100% |
| forward_backward | 282.30 ms | 86.0% |
| fetching_batch | 7.41 ms | 2.3% |
| preprocess_inputs | 9.79 ms | 3.0% |
| optim_step（fused AdamW） | 4.68 ms | 1.4% |
| 其余（global token 计数 allreduce、日志/collect、GC、sync 等） | 约 24 ms | 7.3% |

按 `6 × active_params × tokens` 计算，主配置每 rank 每步约 11.07 TFLOPs；以实测 DeepGEMM bf16 峰值 143.8 TF 计，理想计算下界 **77.0 ms**（forward_backward 实测 282 ms → 计算 SOL 27.3%；整步 328 ms → 23.5%）。topk8 每步约 13.85 TFLOPs，理想下界 96.3 ms vs 357.5 ms → 26.9%。

### 4.2 TorchKineto profile（`profile_topk6_rank0_trace.json.gz`，steady step3；ProfilerStep 344.11 ms）

注意：profiler 有采样与同步扰动；kernel 总时长按 stream 累加为 412.34 ms（高于墙钟因通信/计算 stream 重叠），共 **3,542 个 GPU kernel**：

| 组 | 时间 | kernel 数 | 占比 | 主要来源 |
| --- | ---: | ---: | ---: | --- |
| NCCL | **125.54 ms** | 13 | 30.4% | 8×bf16 `AllReduce_Sum` 96.61 ms（梯度同步，PCIe 无 NVLink）+ 1×int64 2-element `AllReduce_Sum_u64` 28.74 ms（trainer 每步 `global_token_counts` 同步，含跨 rank 等待）+ 小 kernel |
| cutlass GEMM | 109.10 ms | 339 | 26.5% | PyTorch/cuBLAS 选 `cutlass_80_tensorop_bf16_s16816gemm`（SM80 模板），单 kernel 30.4/14.1/13.6/13.2 ms 等 |
| Triton（inductor 局部编译） | 70.02 ms | 2,030 | 17.0% | mHC/rope/loss/norm 等 pointwise/reduction；平均 34 µs/kernel |
| ATen elementwise | 48.52 ms | 639 | 11.8% | clamp/add/silu/where 等 |
| ATen index/gather | 21.81 ms | 48 | 5.3% | embedding/indexing backward、gather |
| 其他 | 19.76 ms | 259 | 4.8% | indexing/broadcast 等 |
| ATen reduce | 11.04 ms | 98 | 2.7% | sum/mean reduce |
| GEMM（SIMT fp32） | 6.51 ms | 104 | 1.6% | magma_sgemmEx / cutlass simt（fp32 参数） |
| softmax / copy | 0.04 ms | 12 | ~0% | — |

GPU annotations 还显示：每层 HcPre/HcPost 编译图各约 5.2 ms（8 次约 42 ms）、AdamW step 约 3.7 ms、FSDP pre_forward 很小；NCCL 主导（30%）与 3,500+ 小 kernel 的发射/碎片化是当前主要软件开销。

### 4.3 与硬件设计上限的差距与下一步

- 实测上限：RTX PRO 4500 bf16 dense GEMM **143.8 TF**（DeepGEMM `nv_dev`，8192³；第三方 dense 约 202 TF）；HBM/GDDR7 名义 896 GB/s、实测 copy 739 GB/s。本 100M 模型每步权重读取仅 196 MB（bf16），计算下界远大于带宽下界，属算力/发射受限而非显存带宽受限（显存仅用 22.5/31.4 GiB）。
- 当前达到 143.8 TF 的 **23.5%**（topk6）/ **26.9%**（topk8），剩余差距来自：
  1. **通信 30%**：无 NVLink + `NCCL_P2P_DISABLE=1` 的 PCIe allreduce；每步 2-elem int64 `global_token_counts` allreduce 是同步 barrier（profile 28.7 ms，含 rank 间 skew），可考虑合并/异步化或用数据元信息消除；
  2. **Eager/小 kernel**：3,542 kernels/step，Triton 2,030 + elementwise 639；mHC Sinkhorn/Indexer/MoE dispatch 未全融合；整块 inductor 编译 >300 s 不可用，attention 编译被 attn_gym autograd 阻断；
  3. **GEMM 形状与内核**：cutlass_80 SM80 模板、小 expert/小序列形状，未用 SM120 DeepGEMM/自定义 grouped GEMM；4 层 wide 模型注意力 FLOP 占比低但仍有 indexer/mHC 固定开销；
  4. **固定 CPU/数据开销**：fetch+preprocess 中位 17 ms（约 5%），optim 4.7 ms。
- 进一步逼近上限的路线（超出本轮 TorchTitan eager 配方）：SM120 融合 MoE/indexer/mHC kernels（DeepGEMM grouped、TileKernels）、消除每步 token 计数同步 allreduce、GraphTrainer/CUDA graphs、缩短编译路径的 block compile；同时需保留参考实现逐位/收敛对照。注意 DeepGEMM/TileKernels 为 forward-only 或需自定义 autograd，且 grouped 布局要求对齐，集成成本与收益需单独评估。

## 5. 证据文件

- `summary_topk6.json` / `summary_topk8.json`：正式 1 分钟运行摘要（参数、窗口、steady 统计、loss、显存）。
- `metrics_topk6.csv` / `metrics_topk8.csv`：日志采样点（每 10 步）。
- `v41f_opt_100m_topk6_8gpu_1min_140steps.log`（61.462 s，退出码 0）、`v41f_opt_100m_topk8_8gpu_1min_130steps.log`（61.673 s，退出码 0）。
- `job_config_topk6.json` / `job_config_topk8.json`：TorchTitan 配置快照。
- `structured_logs_rank0_topk6.jsonl` / `structured_logs_rank0_topk8.jsonl`：逐 step 阶段计时（140 / 130 步）。
- `profile_topk6_rank0_trace.json.gz`：Kineto trace（steady step3）。
- `sweep_summary.csv`：结构/配置扫参汇总（基线、base40 优化、topk2/4/6/8、E4、wide6 等）。
- 配方与补丁：`recipes/c4_v41_gpu.py`（含 `V41_VARIANT` 全部候选与编译开关）、`scripts/patch_v41_cuda_runtime.py`（fused attention + CUDA shim）、`scripts/run_train_v41_opt_8gpu.sh`（最优运行入口）。

## 6. 限制

- 100M 裁剪模型仅用测试 tokenizer 与随机初始化训练 1 分钟，用于硬件/架构吞吐测试，不代表官方 552B/510GB 精度与吞吐。
- `wide4_topk6/8` 是 4 层 dim1024 的结构裁剪，仍保留 V4.1-Flash 的 CSA2/mHC/indexer/MoE/SparseIndexerLoss，但不保留官方 40 层压缩拓扑；保留 40 层拓扑的最佳运行时结果见 `base40_v32k` 行（10,960 tps/rank，2.91 TF）。
- `wide4_topk8` 激活全部 8 个 routed experts，实际退化为稠密加权专家和，仅作硬件利用率上限，质量/稀疏性不代表 MoE 设计目标。
- 未测实际功耗/频率；MFU 按实测 143.8 TF dense GEMM 峰值折算，不同口径（TorchTitan A100 312TF fallback、第三方 202TF）已在表中分别注明。
