# 本次运行证据（2026-12-24）

## 运行环境
- K8s：h3c GPU 集群，节点 `h3c0`，Pod `gpu-batch/tt-npu-explore`，`nvidia.com/gpu: 2`，镜像 `localhost/devbox:cuda13.0.2-rdma-v3-full`。
- Python 3.12.3，`torch==2.15.0+cu132`，`torchtitan==0.4.0`，`tokenizers==0.23.2`。
- 2× NVIDIA RTX PRO 4500 Blackwell（31.37 GiB/卡），驱动 595.84 / CUDA 13.2。

## 执行命令（在 Pod 内）
```bash
cd /work/repo
export PYTHONPATH=/work/repo NCCL_P2P_DISABLE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 \
       NGPU=2 DP_SHARD_DEGREE=2 TRAIN_STEPS=150 LOG_FREQ=1 DUMP_FOLDER=/work/repo/outputs/final_1min
python -m torch.distributed.run --nnodes=1 --nproc_per_node=2 \
  --rdzv_backend=c10d --rdzv_endpoint=localhost:0 \
  --local-ranks-filter=0 --role rank --tee 3 \
  -m torchtitan.train --module recipes.c4_v4_gpu --config deepseek_v4_c4_2gpu \
  > /work/final_1min.log 2>&1
```

实际记录：进程退出码 0，进程 wall 70.11s；训练窗口（`Training starts at step 1` 13:12:16.667 → `Training completed` 13:13:17.053）**60.386s**；150 步 loss 从 8.05223 降至 2.39446。

## 文件
- `final_1min.log`：完整训练 stdout/stderr（含配置、日志与 150 步指标）。
- `summary.json`：结构化摘要（模型/并行/指标/环境/适配说明）。
- `metrics.csv`：从日志解析的 150 步 loss/grad_norm/tps/tflops/memory/mfu。
- `job_config.json`：本次 `Trainer.Config` 配置快照（由 torchtitan 写出）。
- `structured_logs/`、`tb/`：torchtitan 结构化日志与 TensorBoard 事件文件。
- `k8s-evidence.txt`：Pod YAML、节点 GPU 可分配量/型号/驱动、GPU 占用计数。

## 优化证据
性能瓶颈分析、逐步优化对比与优化后运行证据在 `results/optimization/`（`README.md`、`summary.json`、`optimized_100_1min.log`、`optimized_150.log`、`benchmarks.jsonl`、`profile_*.txt`）。

## 8 卡单节点证据
`results/optimization_8gpu/`：`README.md`、`summary.json`、`gpu8_final_100.log`、`gpu8_benchmarks.jsonl`、`profile8_iter4_rank0.txt`、`structured_logs_rank0.jsonl`，以及 DeepSeek 开源算子（DeepGEMM SM120 / TileKernels mHC 等）评估 `deepseek_kernels/`。

## V4.1-Flash 100M 裁剪测试
`results/optimization_v41f_100m/`：最新 DeepSeek-V4.1-Flash 架构 100M 裁剪模型（99,867,024 参数）在 h3c0 8×GPU 的 1 分钟测试（40 步 / 60.811s / loss 10.85378→2.94712 / 9.93GiB/GPU），含 `README.md`、`summary.json`、`metrics.csv`、原始日志、`job_config.json` 与官方 config 参照。

## 说明
本次任务按用户要求在 **h3c K8s 集群单节点申请 2 块 GPU** 完成训练。由于该集群节点只有 NVIDIA GPU，而 `torchtitan-npu` 强依赖昇腾 `torch_npu`/CANN 无法在 NVIDIA 上运行，本次采用其锁定的上游 TorchTitan 0.4.0 + 同源 DeepSeek-V4 debugmodel/C4/tokenizer 资产完成 GPU 冒烟；适配细节见仓库根目录 `README.md` 与 `recipes/c4_v4_gpu.py`。
