# deepseek_model_train

> 2× GPU / 1 节点 K8s 上使用 **TorchTitan 0.4.0 + DeepSeek-V4 debugmodel + C4 测试数据** 完成的 1 分钟冒烟训练。
>
> - 框架参考：[CANN/torchtitan-npu](https://gitcode.com/cann/torchtitan-npu)（commit `801a830a16f04c6bf3a3569a5aa2f166b4cc6ebd`）
> - 数据：[tests/assets/c4_test/data.json](https://gitcode.com/cann/torchtitan-npu/blob/master/tests/assets/c4_test/data.json)（2000 条 C4 抽样，`sha256=07a274d2f6c903fd1c491260be302f99383930d31656f50de33ef467af6643b1`）
> - 集群参考：[h3c-gpu-cluster.html](https://docs.ai4everyone.top/projects/infra/files/docs/external/domains/h3c-gpu-cluster.html)

## 1. 环境与关键说明

- **K8s 集群**：h3c GPU 集群（API `https://192.168.1.189:6443`，4 节点，每节点 8× NVIDIA RTX PRO 4500 Blackwell，32GB 显存/卡，驱动 595.84 / CUDA 13.2）。
- **本次任务**：在单节点 `h3c0` 上申请 **2 块 GPU**，基线 Pod `tt-npu-explore` 运行 DeepSeek-V4 debugmodel 在 C4 测试集上的训练 **150 steps / 60.386s**（退出码 0）；性能优化见 §2.2（优化 profile 100 步/61.58s，tokens/s 约 ×3.0）。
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

## 3. 目录

- `data/c4_test/data.json`：从 torchtitan-npu 拉取的 2000 条 C4 测试数据（JSONL）。
- `assets/deepseek_v3/`：从 torchtitan-npu 拉取的 DeepSeek-V3 测试 tokenizer 资产。
- `recipes/c4_v4_gpu.py`：`deepseek_v4_c4_2gpu`（基线）与 `deepseek_v4_c4_2gpu_optimized`（优化 profile）训练配方（2 卡、DeepSeek-V4 debugmodel、C4 + tokenizer，含 GPU 环境适配与性能开关）。
- `scripts/bootstrap_env.sh`：Python 3.12 venv 安装脚本（`torch==2.15.0+cu132`、`torchtitan==0.4.0`、`tokenizers==0.23.2`，兼容 devbox 与 sfagg-gpu 镜像）。
- `scripts/run_train_2gpu.sh`：2 卡 `torchrun` 启动脚本（默认 `CONFIG=deepseek_v4_c4_2gpu_optimized`；基线用 `CONFIG=deepseek_v4_c4_2gpu`）。
- `k8s/pod-2gpu.yaml`：基线运行实际申请的 2 GPU Pod 清单；`k8s/pod-2gpu-optimized.yaml`：优化运行使用的 sfagg-gpu 2 GPU Pod 清单。
- `k8s/job-2gpu-1min.yaml` + `k8s/deploy.sh`：从零创建环境并复现 1 分钟优化训练（100 步）的 K8s Job 清单（`nodeName: h3c0`，2 GPU，48Gi 内存，initContainer 用 devbox 拉取数据，主容器用 sfagg-gpu 编译/训练，ConfigMap 挂载 recipe/脚本）。
- `results/`：基线运行证据；`results/optimization/`：瓶颈剖析、变体基准与优化运行证据。

## 4. 在本地重新运行（已有 venv/代码环境时）

```bash
bash scripts/bootstrap_env.sh .venv
PYTHON_BIN="$PWD/.venv/bin/python" TRAIN_STEPS=100 LOG_FREQ=1 \
  bash scripts/run_train_2gpu.sh
# 复现旧基线：CONFIG=deepseek_v4_c4_2gpu PYTHON_BIN="$PWD/.venv/bin/python" TRAIN_STEPS=150 bash scripts/run_train_2gpu.sh
```

在 K8s 上提交可复现 Job（需要具备 `gpu-batch` 创建权限的 kubeconfig）：

```bash
KUBECTL="kubectl --kubeconfig ~/.kube/h3c-gpu-admin.conf" bash k8s/deploy.sh
```

## 5. 证据索引

- 原始训练日志（基线）：`results/final_1min.log`
- 优化证据：`results/optimization/`（`README.md`、`summary.json`、`benchmarks.jsonl`、`optimized_100_1min.log`、`optimized_150.log`、`profile_*.txt`）
- 指标摘要：`results/summary.json`、`results/metrics.csv`
- 训练配置快照：`results/job_config.json`
- TensorBoard 事件与结构化日志：`results/tb/`、`results/structured_logs/`
- K8s 对象与节点 GPU 证据：`results/k8s-evidence.txt`
- 上游源码：`torchtitan-npu` commit `801a830a16f04c6bf3a3569a5aa2f166b4cc6ebd`；数据/ tokenizer 的 sha256 记录在 `results/summary.json`
