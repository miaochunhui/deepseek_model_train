# DeepSeek 开源算子评估（RTX PRO 4500 / SM120）

评估时间：2026-12-24；运行环境：h3c0 `deepseek-perf-8gpu`（8× RTX PRO 4500 Blackwell，sm_120，驱动 595.84 / CUDA 13.2，`torch 2.15.0+cu132`，`sfagg-gpu:20261118v6`）。

## 拉取的仓库与结论

| 仓库 | 版本/commit | SM120 / RTX PRO 4500 适用性 |
| --- | --- | --- |
| [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | main `09e7d8e7edfb12b84042526bff814844b2c1dbbf`；**`nv_dev` `7292e7b`** | main 仅 SM90/SM100；**`nv_dev` 新增 SM120**（target `compute_120f`/`sm_120f`），实测可编译运行 |
| [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) | `98cea92` | 不支持：`setup.py` 仅 `sm_100a`/`sm_103a` |
| [deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP) | main 2026-12-24 | 不适用：要求 NVLink、CUDA 13.1+、NCCL 2.32.3；本节点无 NVLink 且 NCCL 2.30.7 |
| [deepseek-ai/TileKernels](https://github.com/deepseek-ai/TileKernels) | `370fc7f`；PyPI `tile-kernels==2.2.0` | 官方 SM90/SM100；但 **TileLang 0.1.16 可在 SM120 编译运行**，实测 mHC/Sinkhorn kernel 可用 |
| [deepseek-ai/DeepSelect](https://github.com/deepseek-ai/DeepSelect) | main 2026-12-24 | 不支持：仅 `sm_100a`/`sm_103a` |

## DeepGEMM `nv_dev` 构建记录（SM120）

来源：`deepseek-ai/DeepGEMM` 分支 `nv_dev`（tarball 根目录 `deepseek-ai-DeepGEMM-7292e7b`）。依赖：
- DeepJIT 子模块：`deepseek-ai/DeepJIT` `2efdab421e1cfb17fe8bc20e11ca72aa6d0e6c43`
- CUTLASS 子模块：`NVIDIA/cutlass` `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`（仅 `include/cutlass` + `include/cute`）
- Python 3.12 + CUDA headers：容器自带 `/usr/local/cuda`（nvcc 13.0），PyTorch wheel 带 CUDA 13.2 headers `/work/venv/lib/python3.12/site-packages/nvidia/cu13/include`

构建时遇到并处理的两个环境问题（未改动 DeepGEMM 核心 kernel）：
1. DeepJIT `include/deep_jit/utils/exception.hpp` 依赖 `elfutils/libdwfl.h`（镜像未装）；本地替换为无 libdw 的 stub（只影响异常栈源行显示，`dladdr` 符号仍保留）。
2. 编译/运行时需要 CUDA 13.2 头文件：设置 `CPLUS_INCLUDE_PATH=/work/venv/lib/python3.12/site-packages/nvidia/cu13/include` 和 `LIBRARY_PATH=/work/venv/lib/python3.12/site-packages/nvidia/cu13/lib:/usr/local/cuda/lib64`。

构建/运行环境变量：`DG_JIT_CACHE_DIR=/work/dg_jit_cache`，安装命令 `pip install --no-build-isolation --no-deps /work/DeepGEMM`。成功构建 `deep_gemm 2.8.2+local`。

## 基准结果

复跑脚本：`bench_deepseek_gemm.py`（输出见 `../deepseek_kernels_bench.txt`）。1× RTX PRO 4500 Blackwell，bf16：

### Dense BF16 GEMM（DeepGEMM `bf16_gemm_nt` vs PyTorch `matmul`/cuBLAS）

| 形状 M×N×K | DeepGEMM ms / TFLOPS | PyTorch ms / TFLOPS | 加速 |
| --- | ---: | ---: | ---: |
| 65536×256×256 | 0.065 / 132.2 | 0.075 / 114.1 | 1.16× |
| 65536×512×256 | 0.141 / 121.9 | 0.151 / 113.8 | 1.07× |
| 65536×4096×128 | 0.751 / 91.5 | 0.825 / 83.3 | 1.10× |
| 65536×256×2048 | 0.527 / 130.3 | 0.585 / 117.5 | 1.11× |
| 8192×8192×8192 | 7.644 / 143.8 | 8.047 / 136.6 | 1.05× |

### Grouped BF16 GEMM（4 experts，R=196608，K=256；DeepGEMM `m_grouped_bf16_gemm_nt_contiguous` vs `torch._grouped_mm`）

| N | DeepGEMM ms / TFLOPS | torch._grouped_mm ms / TFLOPS | 加速 |
| ---: | ---: | ---: | ---: |
| 512 | 0.442 / 116.7 | 0.528 / 97.7 | 1.19× |
| 256 | 0.273 / 94.2 | 0.271 / 95.0 | 0.99× |

说明：grouped DeepGEMM 要求输入按 expert 分段对齐到 32/64/128，基准中已按 alignment=128 构造 padded 输入和 labels；TorchTitan 实际 routed tokens 不保证对齐。

### TileKernels mHC / Sinkhorn（T=65536，mhc=4，dim=256，bf16）

脚本：`bench_tilekernels_mhc.py` / `bench_tilekernels_mhc_time.py` / `bench_tilekernels_mhc_breakdown.py`。

- `mhc_sinkhorn_fwd`：0.034 ms（TileLang 在 SM120 编译运行成功）
- `mhc_pre_split_mixes_fwd + mhc_sinkhorn_fwd`：0.077 ms
- HcPre：
  - TileKernels+DeepGEMM 前向：0.694 ms vs TorchTitan ref 3.827 ms（含 DeepGEMM `tf32_hc_prenorm_gemm` + reduce/rmsnorm + split mixes + sinkhorn + apply mix）
  - 自建完整 autograd fwd+bwd：6.185 ms vs TorchTitan 编译版 5.599 ms（逐项耗时：apply_bwd 0.57、sinkhorn_bwd 0.24、split_bwd 0.09、reduce_bwd 0.03、fp32 prenorm 反向 cast/matmul/add ~4.5 ms）
  - 数值梯度：dx 相对均值差 1.25e-3（bf16 舍入）、dfn 9.6e-5、dscale 1.8e-4、dbase 1.2e-4
- HcPost：
  - TileKernels fwd+bwd 1.054 ms vs TorchTitan 编译版 1.531 ms（每次省 ~0.48 ms，每步 8 次约 0.7%）
  - 前向/梯度与参考差异在 bf16 舍入级别（maxdiff ≤0.0156 / fp32 mix grad ~7.6e-6）

## 为什么本轮不集成进训练配方

1. **DeepGEMM 是 forward-only**：训练需要自定义 autograd（Linear/GroupedLinear 反向需再做 GEMM），grouped contiguous 还要求对齐与 padding；而当前 8 卡 step 中 cutlass kernel 总时长 58 ms（约 13%），即使理想加速 10% 也只有 ~6 ms（~1%），并需处理动态 expert token 计数下的布局与 CUDA graph 兼容性。
2. **FlashMLA / DeepEP / DeepSelect**：架构或互联（NVLink）不支持，无法用于 RTX PRO 4500 无 NVLink 节点。
3. **TileKernels**：虽然 kernel 在 SM120 可运行，但完整 HcPre autograd 比 TorchTitan 编译版更慢；HcPost 单步收益 ~0.7%，且新增 `tilelang`/`tile-kernels` 依赖与 8 进程冷启动 JIT 编译成本（1 分钟冒烟测试中不可忽略）。

因此本轮保持训练配方不引入这些额外依赖，将评估脚本与数据保存在 `results/optimization_8gpu/deepseek_kernels/` 以便后续在更大模型/更长训练（可摊薄编译、需要 FP8/FP4 或 MQA kernel）时继续使用。
