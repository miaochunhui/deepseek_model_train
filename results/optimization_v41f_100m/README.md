# DeepSeek-V4.1-Flash 100M 裁剪模型 8×GPU 单节点 1 分钟测试（2026-12-25）

## 1. 目标与模型来源

将最新版 **DeepSeek-V4.1-Flash**（官方 `DeepSeek-V4.1-Flash-1214` checkpoint 架构，与 1017 的 `config.json` 逐字段一致）先裁剪到约 **100M 参数**，再在 h3c K8s 单节点 8×NVIDIA RTX PRO 4500 Blackwell 上完成 1 分钟训练测试。

- 官方模型卡/配置来源：ModelScope `deepseek-ai/DeepSeek-V4.1-Flash-1214`（公开 48 个 safetensors 分片约 510GB，MIT；本次**不加载**预训练权重，只使用其架构/config 做 100M 裁剪与随机初始化训练）。
- 模型实现：`torchtitan-npu` 的 `torchtitan_npu.models.deepseek_v4_1`（40 层 V4.1-Flash CSA2 + 分层 indexer + mHC 等完整实现），通过 `scripts/patch_v41_cuda_runtime.py` 去除 NPU 导入副作用并应用纯 PyTorch 的 TorchTitan 0.4.0 backport，在 CUDA 上运行。
- 官方完整 config（`/home/mch/tt-npu/v41f_official/config.json` 可复核）：40 层、hidden 5120、64 heads、head_dim 512、q_lora 1280、o_lora 1024、o_groups 8、MoE 384 routed + 1 shared、top_k 6、vocab 129280、max_position 1,048,576、`compress_ratios=(0,0)+(2,)*18+(1,)*20`、kv_source `[2,8,14,20]`、index_source `[2,8,14,20,24,28,32,36]`、candidate_source 20、Engram layers `[1,14]`（16M 表）、vision 32 层、MTP/DSpark 3 层。

### 100M 裁剪映射

| 项 | 官方 V4.1-Flash | 裁剪后 100M |
| --- | ---: | ---: |
| 层数 | 40 | **40（保留完整压缩/索引复用拓扑）** |
| dim / n_heads / head_dim | 5120 / 64 / 512 | **256 / 4 / 64** |
| rope_head_dim | 64 | 16 |
| q_lora / o_lora / o_groups | 1280 / 1024 / 8 | 128 / 128 / 4 |
| index_n_heads / index_head_dim / topk | 32 / 128 / 512 | 8 / 32 / 32 |
| candidate_topk_blocks / block_size | 2048 / 8 | 4 / 8 |
| moe_intermediate_size | 2304 | 256 |
| routed experts / top_k / shared | 384 / 6 / 1 | **8 / 2 / 1** |
| vocab_size | 129280 | **32768**（沿用仓内 DeepSeek-V3 测试 tokenizer，实际 token id <2002，词表补齐到 32768） |
| max_context_length | 1,048,576 | 2048（C4 冒烟长度） |
| compress_ratios | (0,0)+(2,)*18+(1,)*20 | **完全相同** |
| kv_source_layers | [2,8,14,20] | **完全相同** |
| index_source_layers | [2,8,14,20,24,28,32,36] | **完全相同** |
| candidate_source_layer | 20 | **20** |
| vision / Engram / MTP+DSpark | 32 层视觉 / 2×16M 表 / 3+3 层 | **全部关闭**（100M 预算无法容纳） |
| **总参数 / 活跃参数** | ~552B（口径不一，见官方 README） | **99,867,024（99.87M） / 44,292,496（44.29M）** |

保留的特征：V4.1-Flash 40 层 KV/indexer 复用拓扑、CSA2 稀疏注意力（sliding window 128 + 压缩 KV + top-k 索引）、分层 indexer/reindex/candidate pool（block size 8）、mHC（hc_mult=4，20 轮 Sinkhorn）、MoE 8 routed + 1 shared（top_k=2，sqrtsoftplus）、SparseIndexerLoss 辅助损失（日志中 `sparse_indexer_loss/mean` 有输出）。

## 2. 运行环境与 CUDA 适配

- 节点：h3c0（H3C UniServer R5300 G6），Pod `gpu-batch/deepseek-v41f`，`nvidia.com/gpu: 8`，镜像 `docker.io/library/sfagg-gpu:20261118v6`。
- GPU：8× NVIDIA RTX PRO 4500 Blackwell（sm_120，32623 MiB/卡，驱动 595.84 / CUDA 13.2；PCIe PXB/PIX，无 NVLink）。
- 软件：`torch 2.15.0+cu132`、`torchtitan 0.4.0`、`tokenizers 0.23.2`、`tyro 1.0.17`、`torchtitan-npu` DeepSeek-V4.1 模型源码。
- 关键适配（见 `scripts/patch_v41_cuda_runtime.py` 与 `recipes/c4_v41_gpu.py`）：
  1. `torchtitan_npu/__init__.py`、`patches/__init__.py`、`ops/__init__.py`、`patches/torch_npu/*` 替换为无 NPU 副作用的 shim（`is_a5()=False`）；模型包 `__init__` 移除依赖 `torch_npu` 的 checkpoint adapter 导入。
  2. 显式导入纯 PyTorch 的 TorchTitan 0.4.0 backport：split-aware RoPE、`LimitedSwiGLU`/pre-W2 router score（MoE patch + token dispatcher）、`BatchedLinear`、mHC Sinkhorn epsilon/HcPost patch、`Module.named_preserve_dtype_params`。
  3. `DeepSeekV41Model` 的 V4.1 校验/FSDP 路径跑在 upstream TorchTitan 0.4.0 上；`ParallelismConfig(data_parallel_replicate_degree=8, data_parallel_shard_degree=1)`，日志显示 HSDP/FSDP2 包装；`fp32_param_patterns` 保留 hc_attn_pre/hc_ffn_pre/attn_sink 参数为 fp32。
  4. 注意力使用 `attn-gym` 的 `gather_attn(..., impl="reference")`（V4.1 NPU 模型代码的参考路径，无需 Triton/TileLang/CANN 融合 kernel）；CUDA 上可运行但性能远低于生产融合 kernel。
  5. 仍设置 `NCCL_P2P_DISABLE=1`（同前序实验：该容器/驱动默认 P2P/CUMEM 初始化挂起）。
  6. TorchTitan 对未知 GPU 名称回退 A100 峰值 3.12e14 计算 MFU（日志 0.17%）；按本次 DeepGEMM 实测 RTX PRO 4500 bf16 峰值约 143.8 TFLOPS 折算，0.508 TFLOPS 约 0.353% MFU。

## 3. 最终 1 分钟测试结果

命令（Pod 内；`scripts/run_train_v41_8gpu.sh` 默认即此配置）：

```bash
cd /work/repo
export TORCHTITAN_NPU_ROOT=/work/torchtitan-npu PYTHON_BIN=/work/venv/bin/python
NGPU=8 SEQ_LEN=2048 MICROBATCH_MULT=1 TRAIN_STEPS=40 \
DP_REPLICATE_DEGREE=8 DP_SHARD_DEGREE=1 EP_DEGREE=1 \
bash scripts/run_train_v41_8gpu.sh > /work/bench/v41f_100m_8gpu_1min_40steps.log 2>&1
```

| 指标 | 结果 |
| --- | --- |
| 模型 | DeepSeek-V4.1-Flash 裁剪版，总参数 **99,867,024（99.87M）**，活跃参数 44,292,496（44.29M） |
| 并行 / 单步 tokens | 8 GPU 单节点，DDP replicate=8 / dp_shard=1 / ep=1；2048 tokens/rank/step，**16,384 global tokens/step** |
| 步数 / 训练窗口 | **40 步 / 60.811 s**（`14:34:07.481` → `14:35:08.292`，含首步 12.592s 初始开销与末 2s 同步） |
| 进程总 tokens | 655,360 |
| 窗口全局吞吐 | **10,777 tokens/s** |
| 稳态 step（39 步均值） | **1,185.08 ms**（中位 1158ms，min 1126 / max 1483ms） |
| 稳态 tps/rank | **1,734.8** 均值（后期稳定约 1,798）；全局约 **13,878.8 tokens/s** |
| TFLOPs / MFU | 0.508 TFLOPs；TorchTitan 打印 0.163%（A100 fallback）/ 按 RTX PRO 4500 实测峰值折算约 **0.353%** |
| 显存 | 模型初始化 0.51 GiB；训练峰值 **9.93 GiB/GPU**（31.64%） |
| loss / grad_norm | **10.85378 → 2.94712**（min 2.85085 @ step38）；grad_norm 2.4532 → 0.3404 |
| SparseIndexerLoss/mean | 0.001221（step1）→ 0.000963（step40） |
| 退出码 | **0** |

loss 轨迹：step1 10.85378 → step2 9.36332 → step10 4.76720 → step20 3.20760 → step30 2.89056 → step38 2.85085（最低）→ step40 2.94712（lr 衰减/噪声）。

证据：`v41f_100m_8gpu_1min_40steps.log`、`metrics.csv`、`summary.json`、`job_config.json`、`structured_logs_rank0.jsonl`。

## 4. 复现入口

- 训练配方：`recipes/c4_v41_gpu.py`（自定义 flavor `deepseek_v4_1_100m_text`，register 后调用 `build_model_config`）。
- CUDA 兼容补丁：`scripts/patch_v41_cuda_runtime.py <torchtitan-npu 目录>`。
- 环境安装：`scripts/bootstrap_env.sh`（已含 `tyro>=1.0.5`）。
- 启动脚本：`scripts/run_train_v41_8gpu.sh`（默认 NGPU=8、SEQ_LEN=2048、TRAIN_STEPS=40、DDP replicate=8）。
- K8s：`k8s/pod-v41f-8gpu.yaml`（实际 8 GPU Pod）、`k8s/job-v41f-8gpu-1min.yaml` + `k8s/deploy-v41f.sh`（从零复现：克隆 torchtitan-npu、打 CUDA shim、装 venv、训练 40 步）。
- 本地复现步骤（已有 Pod/venv 时）：
  1. `kubectl exec ... -- bash -lc "cd /work/repo && TORCHTITAN_NPU_ROOT=/work/torchtitan-npu bash scripts/run_train_v41_8gpu.sh"`；
  2. 或从零：把仓库文件放入 `/work/files`，在 `/work/src` 克隆 `torchtitan-npu`，执行 `python3 scripts/patch_v41_cuda_runtime.py /work/torchtitan-npu`，`bash scripts/bootstrap_env.sh /work/venv` 后运行启动脚本。

## 5. 限制与说明

- 本测试验证的是 **V4.1-Flash 架构的 100M 裁剪模型 + 随机初始化训练闭环**，不是官方 510GB 权重的精度复现；官方权重未加载。
- 为把参数压到约 100M，关闭了 vision、Engram 表、MTP/DSpark，并将 max_context_length 从 1M 收到 2048；词表缩到 32768 且使用仓内测试 tokenizer（实际 id<2002）。
- 当前 CUDA 路径走 attention/indexer 的纯 PyTorch reference（`impl="reference"`）与 eager 执行，单卡/8 卡吞吐较低（约 1.7k–1.8k tps/rank），不能代表生产融合 kernel（AscendC/Triton/DeepGEMM）的吞吐；本次未对 V4.1 裁剪模型做性能优化。
- 40 步 / 60.811s 为约 1 分钟窗口；首步 12.592s 为初始数据/模型/参考 attention 首次执行开销。
