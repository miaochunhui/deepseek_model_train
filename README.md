# deepseek_model_train

> 单节点 K8s（2×GPU 与 8×GPU）上使用 **TorchTitan 0.4.0 + DeepSeek-V4 debugmodel + C4 测试数据** 完成的 1 分钟冒烟训练与性能分析。
>
> - 框架参考：[CANN/torchtitan-npu](https://gitcode.com/cann/torchtitan-npu)（commit `801a830a16f04c6bf3a3569a5aa2f166b4cc6ebd`）
> - 数据：[tests/assets/c4_test/data.json](https://gitcode.com/cann/torchtitan-npu/blob/master/tests/assets/c4_test/data.json)（2000 条 C4 抽样，`sha256=07a274d2f6c903fd1c491260be302f99383930d31656f50de33ef467af6643b1`）
> - 集群参考：[h3c-gpu-cluster.html](https://docs.ai4everyone.top/projects/infra/files/docs/external/domains/h3c-gpu-cluster.html)

## 1. 环境与关键说明

- **K8s 集群**：h3c GPU 集群（API `https://192.168.1.189:6443`，4 节点，每节点 8× NVIDIA RTX PRO 4500 Blackwell，32GB 显存/卡，驱动 595.84 / CUDA 13.2）。
- **本次任务**：在单节点 `h3c0` 上先完成 **2 块 GPU** 基线（`tt-npu-explore`，150 steps / 60.386s）与优化（100 步 / 61.58s，tokens/s 约 ×3.0，见 §2.2）；随后在同一类节点申请 **8 块 GPU** 完成单节点 8 卡 1 分钟测试与瓶颈分析（100 步 / 64.479s，稳态全局 1.022M tokens/s，相对 2 卡全局 ×3.82，见 §2.3 与 `results/optimization_8gpu/`）。
- **硬件对比规格**：h3c 节点为 H3C UniServer R5300 G6，8× NVIDIA RTX PRO 4500 Blackwell（官方 32GB GDDR7 ECC/卡、896 GB/s、200 W；PCIe 5.0 无 NVLink；节点 240 逻辑 CPU / 约 125GiB 内存）；与昇腾 950PR 8 卡目标机（每卡 HBM 128GiB、实测 HBM copy 1292 GB/s、bf16 GEMM 374 TFLOPS、FP8 741 TFLOPS，现有 7 卡开发机无 UB）的并列口径见 `results/optimization_8gpu/README.md` 与网站预训练页。
- **硬件适配说明**：`torchtitan-npu` 是昇腾 NPU 插件（强依赖 `torch_npu`/CANN，不能在 NVIDIA GPU 上导入执行），而该 K8s 集群只有 NVIDIA GPU。因此本次运行使用 `torchtitan-npu` 在 `requirements.txt` 中锁定的上游 **TorchTitan 0.4.0**，复用其 DeepSeek-V4 debugmodel、上游 `torchtitan_recipes.tests.models.deepseek_v4` 配方结构以及从 `torchtitan-npu` 拉取的 `c4_test` 数据与 DeepSeek-V3 测试 tokenizer，在 CUDA 上执行测试训练。优化器使用通用 AdamW（训练步数/损失可在 `results/` 复核）。
- **K8s 容器内已处理的适配点**（详见 `recipes/c4_v4_gpu.py` 与 `results/summary.json#notes`）：
  1. `NCCL_P2P_DISABLE=1`：该容器/驱动组合下 NCCL 默认 P2P/CUMEM 通信器初始化会挂起；关闭 P2P 后 2-rank `all_reduce` 正常。
  2. **基线与优化 profile**：原始 `deepseek_v4_c4_2gpu`（已发布的 150 步/60.386s 证据）因 devbox 镜像无 C 编译器且 SM120 不在 attn-gym CuTe 的 SM100/103 支持列表，使用 `FORCE_REFERENCE_KERNELS=1` 的纯 PyTorch reference attention/indexer 与 eager 模式。新增 **`deepseek_v4_c4_2gpu_optimized`**（`scripts/run_train_2gpu.sh` 默认）在 `sfagg-gpu:20261118v6` 编译型镜像中使用 Triton fused attention、torch.compile 局部区域、编译 MHC/Sinkhorn 与 indexer-loss、直接 CE、DDP replicate=2、mb32 与 max_docs=128；性能分析与实测见 `results/optimization/README.md`。
  3. `PATCH_DTENSOR_INIT=1`：torch 2.15.0 下 DTensor `trunc_normal_` 拒绝采样可能卡在 `mask.any()`；改为对本地 DTensor shard 直接执行配置的初始化器。

## 2. 本次结果

### 2.1 原始基线（`deepseek_v4_c4_2gpu`；`results/summary.json`）

| 项 | 值 |
| --- | --- |
| 节点 / GPU | `h3c0` / 2× NVIDIA RTX PRO 4500 Blackwell（31.37 GiB 可见/卡） |
| 并行 | FSDP2 `dp_shard=2, ep=1`，`reshard_after_forward=always` |
| 模型 | DeepSeek-V4 `debugmodel`：4 层、dim=256、4 experts、vocab=2048、10,601,565 参数 |
| 数据 | `data/c4_test/data.json`（2000 条 C4 抽样） |
| 训练 | 150 steps，32,768 tokens/step，seq_len=2048，lr=8e-4，AdamW |
| 训练耗时 | **60.386s**（`Training starts at step 1` → `Training completed`）；进程总 wall ≈70.11s（含约 10s 环境/数据初始化） |
| 首末指标 | step 1 loss 8.05223 / step 150 loss 2.39446；grad_norm 3.5895 → 0.2901 |
| 末步吞吐 | 44,852 tps；2.78 TFLOPs；MFU 0.89%；显存 9.77 GiB（31.15%） |
| 退出码 | 0 |

### 2.2 性能优化结果（`deepseek_v4_c4_2gpu_optimized`；`results/optimization/`）

| 项 | 基线（mb8 / reference） | 优化（mb32 / fused+compile+DDP） |
| --- | --- | --- |
| steady step | 370.8 ms | 490.6 ms（4× tokens/step） |
| tps/rank | 44,040 | **133,948（×3.04）** |
| MFU | 0.89% | **2.66%（×3.0）** |
| 显存 | 9.77 GiB | 17.49 GiB（每 1k token **-55%**） |
| 每步全局 tokens | 32,768 | 131,072 |
| loss | 8.05223 → 2.39446（150 步） | 8.08674 → 2.44130（100 步 61.58s） / 2.26689（150 步 85.66s） |

完整瓶颈分析/排障证据：`results/optimization/README.md`、`summary.json`、`profile_pre_opt_mb8.txt`、`profile_opt_mb16.txt`。优化要点：切 sfagg 编译型镜像使用 Triton fused attention、编译局部区域/MHC/Sinkhorn/indexer-loss、直接 CE、indexer chunk=512、DDP replicate=2、mb32/max_docs=128。

### 2.3 单节点 8×GPU 结果与瓶颈（`deepseek_v4_c4_8gpu_optimized`；`results/optimization_8gpu/`）

| 项 | 2×GPU 优化（100 步） | 8×GPU 最终（100 步） |
| --- | ---: | ---: |
| 单步 global tokens | 131,072 | 524,288 |
| 训练窗口 | 61.576 s | **64.479 s**（含首步约 11.6s 编译） |
| 窗口 global tokens/s | 212,862 | **813,116（×3.82）** |
| steady step | 490.56 ms | 514.18 ms |
| steady tps/rank | 133,948 | 127,797 |
| steady 全局 tokens/s | 267,896 | **1,022,378（×3.82，scaling 效率 95.5%）** |
| MFU / 显存 | 2.663% / 17.49 GiB | 2.541% / 17.49 GiB |
| loss（首→末） | 8.08674 → 2.44130 | 8.0845 → **2.43796** |

8 卡瓶颈（rank0 profile，`profile8_iter4_rank0.txt`）：每步 3,649 个 GPU kernel、总 441.7 ms（step 墙钟 514 ms，约 72 ms 为 CPU 发射/同步间隙）；其中 attention gather/indexer ≈108 ms（gather attention 4 个 kernel ≈84 ms + indexing_backward 16.7 ms）、elementwise ≈99 ms、cutlass GEMM ≈58 ms、NCCL 8 路 allreduce ≈57 ms（`NCCL_P2P_DISABLE=1`，PCIe 无 NVLink）、Triton 编译区域 ≈54 ms、cat/copy ≈36 ms。`fetching_batch` 中位 12.8 ms，非主瓶颈；关闭 TB 无收益；CUDA graph 仍被 `torch._grouped_mm` 的 CPU tensor copy 阻断。8 卡全局相对 2 卡 ×3.82（理想 4× 的 95.5%），单卡吞吐 -4.6%。



### 2.4 最新 DeepSeek-V4.1-Flash 100M 裁剪模型测试（`results/optimization_v41f_100m/`）

为验证最新版 V4.1f 架构在 h3c 单节点的可运行性，使用 `torchtitan-npu` 的 `deepseek_v4_1` 模型实现（CUDA 兼容 shim），按官方 `DeepSeek-V4.1-Flash-1214` config 保留 **40 层 V4.1-Flash CSA2 + 分层 indexer + mHC + MoE 复用拓扑**，裁剪 dim 5120→256、heads 64→4、384 experts→8（top_k 6→2）、vocab 129280→32768，关闭 vision/Engram/MTP+DSpark，得到 **99,867,024（99.87M）总参数 / 44,292,496 活跃参数**。

| 项 | 结果（`deepseek_v4_1_100m_c4_gpu`） |
| --- | ---: |
| GPU / 并行 | h3c0 单节点 8× RTX PRO 4500 Blackwell；DDP replicate=8（HSDP/FSDP2），ep=1 |
| 步数 / 序列 | 40 步；seq_len=2048，16,384 global tokens/step，共 655,360 tokens |
| 训练窗口 | **60.811 s**（含首步 12.592s 初始开销） |
| 窗口全局吞吐 | **10,777 tokens/s** |
| 稳态 step / tps | 1,185.08 ms；1,734.8 tps/rank（后期约 1,798，全局约 13,878.8 tokens/s） |
| TFLOPs / MFU | 0.508 TFLOPs；TorchTitan A100 fallback 0.163%，按 RTX PRO 4500 实测峰值折算约 0.353% |
| 显存 / loss | **9.93 GiB/GPU**；loss 10.85378 → 2.94712（最低 2.85085 @ step38） |
| 退出码 | 0 |

说明：仅使用官方架构/config，不加载 510GB 预训练权重；词表用仓内测试 tokenizer；CUDA 路径使用 attention reference（`impl="reference"`）与 eager，未做融合 kernel 性能优化；裁剪版不能代表 552B 原模型精度或吞吐。复现：`recipes/c4_v41_gpu.py`、`scripts/patch_v41_cuda_runtime.py`、`scripts/run_train_v41_8gpu.sh`、`k8s/job-v41f-8gpu-1min.yaml`。

### 2.5 V4.1f ~100M 优化：逼近 RTX PRO 4500 上限（`results/optimization_v41f_100m_opt/`）

在 2.4 基线上继续做结构/编译/批大小优化：保留 V4.1-Flash 架构核心（CSA2 稀疏 attention、分层 indexer、mHC 20 轮 Sinkhorn、MoE routed+shared、SparseIndexerLoss），将模型裁剪为 4 层 dim1024、head_dim128、MoE 8 routed+1 shared / inter768 / top_k=6、vocab4096（总参数 **98,130,312**，活跃 **75,061,640**）；启用 fused Triton gather_attn、HcPre/HcPost/indexer-loss 全图编译、9 个局部编译区域（含 `moe_pre_w2_weighting`）、bf16 梯度归约、MB=12（24,576 tokens/rank/step）与 `LOG_FREQ=10`。

| 项 | 基线 `e3ee6a2` | 优化主配置 `wide4_topk6` | 极限 `wide4_topk8` |
| --- | ---: | ---: | ---: |
| 步数 / 窗口 | 40 步 / 60.811 s | **140 步 / 61.462 s** | 130 步 / 61.673 s |
| 窗口全局 tokens/s | 10,777 | **447,840（×41.6）** | 414,428（×38.5） |
| 稳态 step 中位 | 1,175 ms | **328.15 ms** | 357.53 ms |
| 稳态 tps/rank（中位） | 1,734.8 | **74,892** | 68,738 |
| 稳态 TFLOPs/卡（中位） | 0.508 | **33.73** | 38.74 |
| 占实测 143.8TF | 0.35% | **23.46%** | **26.94%** |
| 显存/GPU | 9.93 GiB | 22.50 GiB | 27.70 GiB |
| loss（首→末） | 10.85378→2.94712 | 8.86709→2.68132 | 8.86926→2.70437 |

- 同在 40 层原拓扑上只做运行时优化（`base40_v32k`、MB=4 + 编译开关）也可从 1,734.8 → **10,960 tps/rank**（2.91 TF/卡，2.03% 实测峰值，12.81 GiB）。
- topk2→topk4→topk6→topk8 在总参数相同下活跃参数 37.3→56.2→75.1→93.9M，有效算力 18.5→24.7→33.1→38.7 TF/卡；topk8 激活全部 8 个 routed experts，作为利用率上限，显存 88.3%。`wide4_topk6` 保留官方 top_k=6 且显存余量充足，推荐为主配置。
- Kineto profile（topk6 稳态 step3）：3,542 个 GPU kernel；NCCL 125.5 ms（30.4%，其中 8×bf16 梯度 allreduce 96.6 ms + 每步 2-elem int64 token 计数同步 allreduce 28.7 ms）、cutlass SM80 GEMM 109.1 ms（26.5%）、Triton 70.0 ms（17.0%）、ATen elementwise 48.5 ms（11.8%）。每步理想计算下界 77 ms vs 实际 328 ms（计算 SOL 23.5%）；剩余差距主要是 PCIe 通信、eager/小 kernel 发射与未用 SM120 专用 GEMM/融合 MoE kernel。
- 失败路径：4 层 wide4 的 `model.block_compile`（inductor）编译 >300 s 不可用于 1 分钟窗口；`COMPILE_ATTN=1` 被 attn-gym `autograd.Function` 重复输入阻断；MB=13/14 出现秒级 collect 停顿、MB=16 OOM，故 MB=12。
- 复现：`V41_VARIANT=wide4_topk6 TRAIN_STEPS=140 LOG_FREQ=10 bash scripts/run_train_v41_opt_8gpu.sh`；证据：`results/optimization_v41f_100m_opt/`（README、summary/metrics/logs/structured logs、profile trace、`sweep_summary.csv`）。

### 2.6 固定模型公平对比：硬件优化降低 loss（`results/optimization_v41f_100m_fair/`）

2.5 同时改了模型结构与词表，loss 不能与 40 层/vocab32768 基线直接比较。为做公平对比，本节固定模型 `base40_v32k`（99,867,024 总参 / 44,292,496 活跃，vocab=32768，完整 40 层拓扑）、数据/tokenizer、AdamW 与学习率 schedule（warmup=2 后恒定 `LR_DECAY_RATIO=0`，`LOG_FREQ=1`），只做运行时/硬件优化：

| 指标（约 1 分钟窗口） | baseline reference/eager MB=1 | 优化·严格同 batch MB=1 | 优化·硬件批处理 MB=4 |
| --- | ---: | ---: | ---: |
| 步数 / 窗口 | 40 步 / 62.114 s | 56 步 / 63.522 s | 48 步 / 62.636 s |
| 单步 tokens/rank（全局） | 2,048（16,384） | 2,048（16,384） | 8,192（65,536） |
| 稳态 step 中位 | 1201.46 ms | **669.48 ms** | 799.55 ms |
| 稳态 tps/rank（中位） | 1,704.6 | **3,059.1（×1.79）** | **10,245.8（×6.0）** |
| 稳态 TFLOPs/卡（占 143.8TF） | 0.453（0.32%） | 0.813（0.57%） | **2.723（1.89%）** |
| 显存/GPU | 9.93 GiB | **4.22 GiB** | 12.81 GiB |
| loss（首→末） | 10.85378→2.85308 | 10.85375→**2.76117** | 10.84556→**2.76429** |
| 最低 loss | 2.77077（step38） | **2.72571（step43）** | 2.75950（step47） |

- **公平性验证**：同 batch MB=1 的 40 个共同 step loss 最大绝对差 0.00705、平均 0.00258、最大相对差 0.2466%（fused attention/bf16 归约舍入）；相同 step40 loss 2.85308 vs 2.85568，轨迹等价。优化的收益是 step 加速 **1.79×**，同约 1 分钟多跑 16 步，末 loss **2.85308→2.76117（-0.0919，-3.2%）**、最低 loss **2.77077→2.72571**；显存降 57.5%。
- **硬件批处理 MB=4**：固定模型下稳态 10,245.8 tps/rank（81,966 global tokens/s）、2.723 TF/卡（baseline 6.0×），同窗口 3.15M global tokens（4.8×），末 loss 2.76429（-3.1%）。但固定 lr 未按 batch 缩放、一分钟内更新次数 48 vs 56，其 loss 与 MB=1 优化相当（2.764 vs 2.761），样本效率低于 MB=1。
- **硬件瓶颈**：固定 40 层 dim256 模型 profile（MB=4）达 **30,914 GPU kernel/step**（NCCL 91.1 ms、elementwise 63.6 ms/5,769 kernel、cutlass 48.5 ms/2,604、Triton 45.1 ms/17,866 等），CPU 发射/小 kernel 调度主导，故 2.72 TF/卡仅实测峰值 1.89%，并未“打满”；MB=6 病理慢（6.9s/step）、MB=8 OOM、CUDA Graph (`reduce-overhead`) 被 HcPre/HcPost 每步 80 次调用的输出覆盖阻断、block_compile >200s。进一步接近峰值需 kernel 融合/CUDA Graph/GraphTrainer/整块编译加速/SM120 专用 GEMM，且需保持数值轨迹等价。
- 复现：`FAIR_MODE=baseline|opt_mb1|opt_mb4 bash scripts/run_train_v41_fair_8gpu.sh`；证据：`results/optimization_v41f_100m_fair/`（README、三份 summary/metrics/logs/structured logs、同 batch loss 对齐、MB=4 Kineto trace、扫参/失败汇总）。注意首次冷编译约 90–157 s，1 分钟窗口需预热编译缓存。

### 2.7 kernel 融合 + CUDA Graph + SM120 GEMM（`results/optimization_v41f_kernel_fusion/`）

在固定 `base40_v32k` 模型/数据/LR/MB4/seed42 上做算子融合与图捕获，数值轨迹保持 bf16/tf32 舍入级等价：

| 指标（约 1 分钟窗口） | baseline MB1 40 步 | 上一轮 opt compiled MB4 48 步 | **本轮 fused stack 93 步** |
| --- | ---: | ---: | ---: |
| 训练窗口 | 62.114 s | 62.636 s | **60.619 s** |
| 稳态 step 中位 | 1201.46 ms | 799.55 ms | **384.18 ms** |
| 稳态 tps/rank | 1,704.6 | 10,245.8 | **21,323.3（×12.5）** |
| TFLOPs/卡（active 口径） | 0.453 | 2.723 | **5.667** |
| loss（首→末） | 10.85378→2.85308 | 10.84556→2.76429 | **10.84550→2.72976** |
| 最低 loss | 2.77077（38） | 2.75950（47） | **2.70461（64）** |
| 峰值显存/GPU | 9.93 GiB | 12.81 GiB | 11.19 GiB |

- **mHC 融合**：TileKernels `mhc_pre_split_mixes/sinkhorn/pre_apply_mix/post` fwd+bwd 替换编译版；单层 HcPre 4.85→1.28 ms（3.8×）、HcPost 2.03→0.50 ms（4.0×）；模型 Triton kernel 17,866→2,827，显存降 1.65 GiB；前后向梯度与参考最大相对误差 ≤1e-4（HcPost bf16 舍入级）。
- **SM120 GEMM**：Pod 内构建 DeepGEMM 2.8.2（nv_dev + 完整 CUTLASS），HcPre 前向接入 `deep_gemm.tf32_hc_prenorm_gemm` + `mhc_reduce_partials_and_rmsnorm_fwd/bwd`；单层 1.312→1.247 ms，模型 step 约再快 5%，loss 一致（前向 max diff ≤2.6e-4）；dense/grouped BF16 基准已评估但小形状不优于 cuBLAS/需自建反向，未替换常规 Linear。
- **MoE 融合/CUDA Graph**：TileKernels `moe_topk_gate_forward/backward`（ids/weights 与参考一致，grad max diff 1.5e-7）+ 固定形状 `keys.topk` 稳定 reorder + `GroupedLinearDense`（8 个专家 masked dense GEMM 替代 `torch._grouped_mm`，因 torch 2.15 `_grouped_mm_cuda` 内部 CPU↔CUDA copy 无法被 CUDA Graph 捕获）+ 固定形状 attention metadata；开启 `DISABLE_CUDA_GRAPHS=0` 成功记录 `Recorded CUDA graph forward_backward`，step 0.799→0.384 s（2.1×）；48 步 loss 对比上一轮最大绝对差 0.01485 / 平均 0.001706 / 最大相对差 0.364%，同 48 步耗时 43.647 s vs 62.636 s。
- **口径提示**：dense masked MoE 实际执行接近稠密 100M 的 FLOPs（8 专家全算、仅 2 专家路由不省 GEMM），按 dense 等效活跃参数折算约 12.8 TF/卡（实测峰值 8.9%）；这是绕过 `torch._grouped_mm` 捕获限制的工程权衡。
- **未完成/受阻**：整块编译根因已定位（`_apply_compile_v4_1` 对 EP=1 也强制 fullgraph=False 导致 40 block 各自重编译；8×32 compile threads 超卖；gather_attn autograd 阻断），已 patch `fullgraph` 策略与 `TORCHINDUCTOR_COMPILE_THREADS=2`（未重新做 200s+ block_compile 计时）；GraphTrainer 需专用模型类/可追踪 gather_attn 等，本轮用内置 forward_backward CUDA Graph 代替；Attention 沿用既有 fused Triton gather_attn，Indexer 仅完成 profile 与 chunk 消融（chunk8192 无收益），完整 indexer 内核融合与 DeepGEMM masked grouped MoE 留作下一步。
- 复现：`bash scripts/run_train_v41_fused_8gpu.sh`（默认 `MHC_BACKEND=tile MHC_PRENORM=deepgemm MOE_GATE=tile MOE_REORDER=compile MOE_LINEAR=dense FIXED_ATTN_METADATA=1 DISABLE_CUDA_GRAPHS=0 TRAIN_STEPS=93`）；证据：`results/optimization_v41f_kernel_fusion/`（README、summary/metrics/logs/structured logs、验证输出、两份 profile trace、消融 CSV）。需预热 TileLang/DeepGEMM/inductor/triton 缓存。

### 2.8 全部遗留项闭合 + SM120 物理上限内核重写（`results/optimization_v41f_kernel_fusion_v2/`）

在完全固定的 `base40_v32k` 模型、数据、优化器与恒定学习率下，先后补齐 2.7 全部四项遗留内容（真分组 BF16 MoE、Indexer 融合、40 层整块编译实测、GraphTrainer 最小与外层图捕获实测），再按硬件物理上限（SOL）与时间线剖析对 mHC 反向、Tensor Core 在线 Top-K Indexer、MoE 数据流、SM120 稀疏注意力与优化器图捕获进行第二轮重写，全面替代稠密 MoE 权宜方案：

| 阶段（固定 40 层 `base40_v32k`，8×RTX PRO 4500） | 1 分钟步数 / 窗口 | 稳态单步中位 | 稳态 tps/rank（全局） | 活跃 TFLOPs/卡（占 144TF） | 峰值显存 | 1 分钟末 loss（最低） | 48 步最大相对差 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 基线 reference/eager MB=1（`8adc821`） | 40 步 / 62.114 s | 1,201.46 ms | 1,704.6（13,637） | 0.453（0.31%） | 9.93 GiB | 2.85308（2.77077） | 参考（MB=1） |
| v8 局部编译 MB=4（`8adc821`） | 48 步 / 62.636 s | 799.55 ms | 10,245.8（81,966） | 2.723（1.89%） | 12.81 GiB | 2.76429（2.75950） | 参考（MB=4） |
| v9 融合 + 稠密 MoE + CG（`093c933`） | 93 步 / 60.619 s | 384.18 ms | 21,323.3（170,587） | 5.667（3.93%） | 11.19 GiB | 2.72976（2.70461） | 0.364%（43.65 s） |
| **本轮公平 1 分钟主方案（MB=4，LF=1）** | **264 步 / 60.477 s** | **136.40 ms** | **60,057.8（480,462）** | **15.961（11.08%）** | **8.45 GiB** | **2.23078（2.22107）** | **0.1534%（30.67 s）** |
| **本轮去日志同步稳态（MB=4，LF=10）** | 50 步 / 29.975 s | **113.29 ms** | **72,308.5（578,468）** | **19.216（13.34%）** | **8.45 GiB** | — | 达 108 ms 通信下界 95.3% |
| **本轮大微批吞吐上限（MB=8 / 12，LF=10）** | 20 步 | **186.11 / 275.87 ms** | **88,032 / 89,086（704k / 713k）** | **23.40 / 23.68（16.2% / 16.4%）** | **14.75 / 21.55 GiB** | — | 通信 100% 掩盖 |

- **四大核心重写（均过冷 L2 `AAAA BBBB`、30× 逐位重复与 CUDA Graph 零差验收）**：
  - **MoE Mega 数据流（`recipes/v41_moe_mega.py`，含前驱 `recipes/v41_grouped_dg.py`）**：O(N) 8 专家计数重排直接写入 DeepGEMM SM120 对齐布局，`w13 → SwiGLU → w2` 全程驻留，单层前反向 964.24→**211.34 us（4.56×，SOL 39.1%@234TF / 63.5%@144TF）**。
  - **mHC 反向融合与寄存器 Sinkhorn（`recipes/v41_tile_mhc_opt.py`）**：单核合并 `x` 读取、GEMM、`addcmul` 与 `apply_mix_bwd`（HBM 流量降 11×），Sinkhorn 全寄存器 20 迭代无 SMEM；HcPre 反向 418.24→**69.89 us（5.98×，SOL 81.0% @ 703.4 GB/s）**、Sinkhorn 反向 38.79→**6.12 us（6.33×）**。
  - **Tensor Core 在线 Top-K Indexer（`recipes/v41_tile_indexer_tc.py`，含前驱 `recipes/v41_tile_indexer.py`）**：SM120 BF16 Tensor Core `tl.dot` 融合 Triton 3.9 `tl.topk` 寄存器内在线 Top-32，消除 134 MiB `scores_BLN` 写回与 `mbtopk`，step 等效耗时 86.43 ms→**0.551 ms（156.8× ref，38.9× v1）**，REINDEX **14.4 us（67.2% 带宽 SOL）**。
  - **SM120 稀疏注意力 + 优化器图捕获（`recipes/v41_attn_sm120.py`）**：重写含 93.75% 补零的 `attn_gym` 稀疏 KV 反向核，全反向 430.9→**130.0 us（3.31×）**；开启 `Optim.Config(enable_cuda_graph=True)` 与 `NUM_PREFETCH_MICROBATCHES=8`。
- **物理瓶颈实证**：最终剖析（`profile_dka_v2_rank0_trace.json.gz`）显示 40 层全部计算并集已压至 **86.44 ms**（前向 33.7 ms + 反向 48.0 ms + 优化器 5.3 ms），8 卡 `NCCL_P2P_DISABLE=1` 200 MB AllReduce 物理下界实测 **68.99 ms**（busbw 5.07 GB/s），MB=4 反向正式受限于节点通信下界；`LOG_FREQ=10` 稳态 **113.29 ms** 达 108 ms 下界的 **95.3%**；增至 MB=8/12 后通信 100% 重叠掩盖，达到 **89,086 tps/rank（全局 712.7k tps，23.68 TF/卡）**。
- **整块编译与 GraphTrainer 闭合验证**：`scripts/patch_v41_block_compile.py` 修复 `gather_attn` 重复张量与环境变量后，40 层整块编译冷 224.8 s / 暖 66.1 s、稳态 336 ms（5 步 loss 最大差 0.041）；`recipes/c4_v41_graphtrainer.py` 跑通上游 `GraphTrainer` FX 追踪（2.175 s）与外层 CUDA Graph（1.882 s，6 步 loss 最大差 0.00116，受 `V41_ATTN_IMPL=reference` 限制）。
- **复现与测试**：`bash scripts/run_train_v41_fused_8gpu.sh`（默认即本轮 DKA v2 264 步配置，已实测 `rc=0`）；可复用测试脚本位于 `tests/`；完整证据位于 `results/optimization_v41f_kernel_fusion_v2/`。

DeepSeek GitHub 算子评估（详见 `results/optimization_8gpu/deepseek_kernels/README.md`）：拉取 DeepGEMM/FlashMLA/DeepEP/TileKernels/DeepSelect；**DeepGEMM `nv_dev`（`7292e7b`）新增 SM120 支持**，在 RTX PRO 4500 上 dense BF16 GEMM 1.05–1.16× 于 PyTorch/cuBLAS（8192³ 143.8 TFLOPS），grouped BF16 N=512 1.19×（N=256 持平）；FlashMLA/DeepSelect 仅 SM100/103、DeepEP 需 NVLink，均不适用；TileKernels 经 TileLang 可在 SM120 运行（Sinkhorn fwd 0.034 ms、HcPost fwd+bwd 1.054 vs 1.531 ms、HcPre 自建 autograd 6.185 vs 编译版 5.599 ms），因 forward-only/对齐/依赖与 JIT 冷启动成本本轮未合入训练配方。

## 3. 目录

- `data/c4_test/data.json`：从 torchtitan-npu 拉取的 2000 条 C4 测试数据（JSONL）。
- `assets/deepseek_v3/`：从 torchtitan-npu 拉取的 DeepSeek-V3 测试 tokenizer 资产。
- `recipes/c4_v4_gpu.py`：`deepseek_v4_c4_2gpu`（基线）、`deepseek_v4_c4_2gpu_optimized`（2 卡优化）与 `deepseek_v4_c4_8gpu_optimized`（8 卡单节点）训练配方；`recipes/c4_v41_gpu.py`：DeepSeek-V4.1-Flash 100M 裁剪模型（`deepseek_v4_1_100m_c4_gpu`）（2 卡、DeepSeek-V4 debugmodel、C4 + tokenizer，含 GPU 环境适配与性能开关）。
- `scripts/bootstrap_env.sh`：Python 3.12 venv 安装脚本（`torch==2.15.0+cu132`、`torchtitan==0.4.0`、`tokenizers==0.23.2`，兼容 devbox 与 sfagg-gpu 镜像）。
- `scripts/run_train_2gpu.sh`：2 卡 `torchrun` 启动脚本（默认 `CONFIG=deepseek_v4_c4_2gpu_optimized`；基线用 `CONFIG=deepseek_v4_c4_2gpu`）；`scripts/run_train_8gpu.sh`：8 卡单节点启动脚本（默认 `NGPU=8`、`CONFIG=deepseek_v4_c4_8gpu_optimized`、`NCCL_P2P_DISABLE=1`）；`scripts/patch_v41_cuda_runtime.py` + `scripts/run_train_v41_8gpu.sh`：V4.1-Flash 100M 裁剪模型 CUDA 适配与 8 卡 1 分钟基线启动；`scripts/run_train_v41_opt_8gpu.sh`：V4.1f ~100M 优化配置（默认 `V41_VARIANT=wide4_topk6`、fused attention + 编译开关 + MB=12）启动；`scripts/run_train_v41_fair_8gpu.sh`：固定 base40_v32k 模型公平对比（`FAIR_MODE=baseline|opt_mb1|opt_mb4`，恒定 LR、`LOG_FREQ=1`）；`scripts/run_train_v41_fused_8gpu.sh`：mHC/MoE 融合 + DeepGEMM SM120 HC GEMM + CUDA Graph 最终配方。
- `k8s/pod-2gpu.yaml`：基线运行实际申请的 2 GPU Pod 清单；`k8s/pod-2gpu-optimized.yaml`：优化运行使用的 sfagg-gpu 2 GPU Pod 清单。
- `k8s/job-2gpu-1min.yaml` + `k8s/deploy.sh`：从零创建环境并复现 2 卡 1 分钟优化训练（100 步）的 K8s Job 清单（`nodeName: h3c0`，2 GPU，48Gi 内存）；`k8s/pod-8gpu-optimized.yaml`、`k8s/job-8gpu-1min.yaml` + `k8s/deploy-8gpu.sh`：8 卡单节点 Pod/Job（8 GPU，32 CPU，64Gi 内存，`deepseek_v4_c4_8gpu_optimized`）。
- `results/`：基线运行证据；`results/optimization/`：2 卡瓶颈剖析、变体基准与优化运行证据；`results/optimization_8gpu/`：8 卡 1 分钟运行、瓶颈 profile、DeepSeek 算子（DeepGEMM/TileKernels 等）评估与基准；`results/optimization_v41f_100m/`：最新 DeepSeek-V4.1-Flash 100M 裁剪模型的 8 卡 1 分钟基线测试（架构/config、日志、指标、job_config、structured log）；`results/optimization_v41f_100m_opt/`：V4.1f ~100M 优化证据（结构扫参、编译/fused attention、1 分钟 topk6/topk8 运行、profile trace、summary/metrics/structured logs）；`results/optimization_v41f_100m_fair/`：固定 base40_v32k 模型的公平对比证据（baseline/opt MB1/opt MB4 三组 1 分钟运行、同 batch loss 对齐、profile trace、扫参/失败汇总）；`results/optimization_v41f_kernel_fusion/`：mHC/MoE 融合 + DeepGEMM SM120 GEMM + CUDA Graph 证据（最终 1 分钟与 48 步等价验证、单元验证、profile、消融）。

## 4. 在本地重新运行（已有 venv/代码环境时）

```bash
bash scripts/bootstrap_env.sh .venv
PYTHON_BIN="$PWD/.venv/bin/python" TRAIN_STEPS=100 LOG_FREQ=1 \
  bash scripts/run_train_2gpu.sh
# 单节点 8 卡（需要 8 GPU）：
# PYTHON_BIN="$PWD/.venv/bin/python" TRAIN_STEPS=100 LOG_FREQ=1 bash scripts/run_train_8gpu.sh
# 复现旧基线：CONFIG=deepseek_v4_c4_2gpu PYTHON_BIN="$PWD/.venv/bin/python" TRAIN_STEPS=150 bash scripts/run_train_2gpu.sh
```

在 K8s 上提交可复现 Job（需要具备 `gpu-batch` 创建权限的 kubeconfig）：

```bash
KUBECTL="kubectl --kubeconfig ~/.kube/h3c-gpu-admin.conf" bash k8s/deploy.sh
```

## 5. 证据索引

- 原始训练日志（基线）：`results/final_1min.log`
- 优化证据：`results/optimization/`（`README.md`、`summary.json`、`benchmarks.jsonl`、`optimized_100_1min.log`、`optimized_150.log`、`profile_*.txt`）
- 8 卡证据：`results/optimization_8gpu/`（`README.md`、`summary.json`、`gpu8_final_100.log`、`gpu8_benchmarks.jsonl`、`profile8_*.txt`、`structured_logs_rank0.jsonl`、`deepseek_kernels/`）
- V4.1-Flash 100M 证据：`results/optimization_v41f_100m/`（`README.md`、`summary.json`、`metrics.csv`、`v41f_100m_8gpu_1min_40steps.log`、`job_config.json`、`structured_logs_rank0.jsonl`、`official_v41f_flash_1214_config.json`）
- V4.1-Flash 100M 优化证据：`results/optimization_v41f_100m_opt/`（`README.md`、`summary_topk6.json`、`summary_topk8.json`、`metrics_topk6.csv`、`metrics_topk8.csv`、`v41f_opt_100m_topk6_8gpu_1min_140steps.log`、`v41f_opt_100m_topk8_8gpu_1min_130steps.log`、`job_config_topk6.json`、`job_config_topk8.json`、`structured_logs_rank0_topk6.jsonl`、`structured_logs_rank0_topk8.jsonl`、`profile_topk6_rank0_trace.json.gz`、`sweep_summary.csv`）
- V4.1-Flash 100M 固定模型公平对比证据：`results/optimization_v41f_100m_fair/`（`README.md`、`summary_base_ref_mb1.json`、`summary_opt_compile_mb1.json`、`summary_opt_compile_mb4.json`、`metrics_*.csv`、`v41f_fair_*steps.log`、`job_config_*.json`、`structured_logs_rank0_*.jsonl`、`loss_equivalence_mb1.json`、`profile_opt_mb4_rank0_trace.json.gz`、`sweep_fair_summary.csv`）
- V4.1-Flash 100M 融合/CUDA Graph/SM120 GEMM 证据：`results/optimization_v41f_kernel_fusion/`（`README.md`、`summary_final_fused_1min.json`、`summary_equiv_48steps.json`、`metrics_*.csv`、`v41f_fused_*.log`、`job_config_*.json`、`structured_logs_rank0_*.jsonl`、`fusion_equiv_48.json`、`verify_tile_*.txt`、`profile_*trace.json.gz`、`sweep_kernel_fusion.csv`）
- 指标摘要：`results/summary.json`、`results/metrics.csv`
- 训练配置快照：`results/job_config.json`
- TensorBoard 事件与结构化日志：`results/tb/`、`results/structured_logs/`
- K8s 对象与节点 GPU 证据：`results/k8s-evidence.txt`
- 上游源码：`torchtitan-npu` commit `801a830a16f04c6bf3a3569a5aa2f166b4cc6ebd`；数据/ tokenizer 的 sha256 记录在 `results/summary.json`
