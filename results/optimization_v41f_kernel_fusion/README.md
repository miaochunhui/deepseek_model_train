# DeepSeek-V4.1-Flash base40_v32k：kernel 融合 + CUDA Graph + SM120 GEMM（2026-12-27）

## 1. 目标与结论

固定上一轮公平对比模型 `base40_v32k`（总参 99,867,024 / 活跃 44,292,496，vocab 32768，完整 40 层拓扑，同一 C4 数据/tokenizer、同一 AdamW + warmup=2 后恒定 LR、MB=4、seed=42），对其做算子融合/编译/图捕获/SM120 GEMM 优化，并要求数值轨迹等价。

**最终结果（1 分钟窗口）**：

| 指标 | 公平基线 baseline reference/eager MB1 40 步 | 上一轮最优 opt compiled MB4 48 步 | **本轮 fused stack 93 步（1 分钟）** |
| --- | ---: | ---: | ---: |
| 训练窗口 | 62.114 s | 62.636 s | **60.619 s** |
| 单步 tokens/rank（全局） | 2,048（16,384） | 8,192（65,536） | 8,192（65,536） |
| 稳态 step 中位 / 均值 | 1201.46 / 1209.28 ms | 799.55 / 814.00 ms | **384.18 / 386.72 ms（CUDA Graph 重放）** |
| 稳态 forward_backward 中位 | 1073.68 ms | 696.00 ms | **266.63 ms** |
| 稳态 tps/rank（中位） | 1,704.6 | 10,245.8 | **21,323.3（×12.5 baseline，×2.08 opt）** |
| 稳态 TFLOPs/卡（TorchTitan active 口径） | 0.453 | 2.723 | **5.667（×12.5 baseline）** |
| 占实测 143.8TF 峰值（active 口径） | 0.32% | 1.89% | **3.94%** |
| loss（首→末） | 10.85378→2.85308 | 10.84556→2.76429 | **10.84550→2.72976** |
| 最低 loss | 2.77077（38） | 2.75950（47） | **2.70461（64）** |
| 显存/GPU | 9.93 GiB | 12.81 GiB | **11.19 GiB** |

**注意 dense MoE 计算口径**：为了让 `torch._grouped_mm` 可被 CUDA Graph 捕获，本轮用 8 个专家 masked dense GEMM 替代 grouped GEMM；因此实际执行的是接近稠密 100M 模型的 FLOPs（8 个专家全部计算、仅激活 2 个的分路由不省 GEMM 计算），按 dense 等效活跃参数约 99.87M 计算，5.667 TFLOPs → **约 12.8 TFLOPs/卡（实测 143.8TF 的 8.9%）**。在 `torch._grouped_mm` 限制解除/换成 graph-safe grouped kernel 前，这是用 ~2× 计算换掉 ~50% 墙钟 CPU/发射开销的权衡。

**严格数值等价验证（48 步，同一 MB4/LR/seed 对比上一轮 opt compiled MB4）**：

- loss 轨迹最大绝对差 **0.01485**、平均绝对差 **0.001706**、最大相对差 **0.364%**；
- step 48 loss：新 2.76349 vs 旧 2.76429（差 -0.0008）；同 48 步新栈耗时 **43.647 s**，旧栈 **62.636 s**；
- 单元测试：HcPre forward `pre/post/comb` max diff ≤2.4e-7（DeepGEMM 路径 ≤2.6e-4，tf32 prenorm 舍入），backward 相对误差 ≤1e-4；HcPost max diff ≤3.9e-3（bf16 末位舍入）；MoE top-k gate ids 完全一致、权重 diff 0、grad max diff 1.49e-7。

## 2. 已实现项

### 2.1 mHC kernel 融合（`recipes/v41_tile_mhc.py`）

- 用 DeepSeek TileKernels 融合 CUDA 核替换编译版 HcPre/HcPost：
  - `HcPreTile`：`mhc_pre_split_mixes_fwd/bwd`、`mhc_sinkhorn_fwd/bwd`、`mhc_pre_apply_mix_fwd/bwd`（V4.1 单遍语义：incoming `pre_mix` 做 collapse，新建的 `pre` 传给下一层，梯度分别回传）；修正了把 `pre_mix` 梯度误计入 split backward 的问题。
  - `HcPostTile`：`mhc_post_fwd/bwd` 单核前反向。
- 效果（单层 T=8192, M=4, D=256 fwd+bwd）：HcPre **4.85 → 1.28 ms（3.8×）**，HcPost **2.03 → 0.50 ms（4.0×）**；模型层面 Triton kernel 数 **17,866 → 2,827**，显存 12.81→11.16 GiB；单元测试 forward/backward 与编译版对齐（见上）。
- 开关：`MHC_BACKEND=tile`（默认仍 compiled，便于回归）。

### 2.2 SM120 专用 GEMM：DeepGEMM `tf32_hc_prenorm_gemm`

- 在 Pod 内从 `/work/DeepGEMM`（nv_dev 2.8.2，CUTLASS 完整 include）构建安装成功（`deep_gemm 2.8.2+local`，JIT cache `/work/dg_jit_cache`）。
- `HcPreTileDeepGEMM`：前向用 `deep_gemm.tf32_hc_prenorm_gemm`（SM120 HyperConnection GEMM：BF16 A × FP32 B，输出 FP32 GEMM partial + sqrsum）接 `mhc_reduce_partials_and_rmsnorm_fwd`；反向用 `mhc_reduce_partials_and_rmsnorm_bwd` + `d_out_mul @ hc_fn` / `d_out_mul^T @ x`。
- 单层 fwd+bwd **1.312 → 1.247 ms**；模型 step 408→388 ms（约 5%）；48 步 loss 与上一轮最大相对差 0.364%；前向 pre/post/comb max diff ≤2.6e-4、backward dx max 0.0156（bf16 舍入）、参数梯度相对误差 ~1e-4。
- 开关：`MHC_PRENORM=deepgemm`（需已安装 deep_gemm 与有效 `DG_JIT_CACHE_DIR`）。
- 其他 DeepGEMM 评估：dense BF16（`bf16_gemm_nt/nn`）在 base40 小形状上比 PyTorch/cuBLAS 慢（0.052 vs 0.043 ms）且 forward-only，未替换常规 Linear；masked grouped BF16 存在但需要固定容量 padded layout + K-grouped 权重梯度，且 `mega_mhc`/Mega MoE/Mega Gate 明确 SM100-only；完整 MoE grouped 替换留作下一步。

### 2.3 MoE 融合与 CUDA Graph 适配（`recipes/v41_tile_moe.py`、`recipes/v41_grouped.py`）

- **Router 融合**：`MoeTopkGateTile` 用 TileKernels `moe_topk_gate_forward/backward` 替换 sqrtsoftplus+top-k+gather+normalize+scale 多 kernel 路径；ids 与参考完全一致、weights 0 差、grad max diff 1.49e-7。
- **dispatch reorder**：新增 `MOE_REORDER=compile`（固定 shape `keys = id*N + arange; keys.topk(...)`，兼容 CUDA Graph；`nonzero` 版本虽等价但依赖动态输出形状，graph 不安全）。
- **GroupedLinear dense-masked**：`GroupedLinearDense` 用 E=8 次 masked dense bf16 GEMM 替代 `torch._grouped_mm`；原因：torch 2.15 `_grouped_mm_cuda` 内部存在 CPU↔CUDA 拷贝，CUDA Graph 捕获报 `Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned`（最小复现已验证，与 layout/offs 无关）。dense 版本所有 shape 静态、offsets 留在 device，可被 CUDA Graph 完整捕获且无需 host sync；5 步 loss 与参考差 ≤0.0005（相对 ~7e-5）。
- **Attention**：保持既有 attn-gym Triton `gather_attn(impl="fused")`（profile 158 主 kernel / 21.2 ms/step）；`COMPILE_ATTN=1` 仍被 attn-gym `autograd.Function` duplicate tensor input 阻断，本轮未改 attention 内核；TileKernels 无 attention 内核、DeepGEMM MQA 仅 FP8/MXFP4，不适用于当前 bf16 indexer。
- **Indexer**：profile 定位 `SparseIndexerLoss._teacher` 1,938 kernels/7.96 ms（chunk 循环展开）；测试 `INDEXER_LOSS_CHUNK_SIZE=8192` 将循环从 16 降到 1，但在 base40+CUDA Graph 稳态无额外收益（forward 0.260s 仍持平），保留 512；InnerIndexer 选择 top-k/gather 的完整融合未接入（无对应 TileKernels 内核，DeepGEMM MQA 格式不匹配）。

### 2.4 CUDA Graph / GraphTrainer

- **CUDA Graph 已打通并用于最终运行**（`DISABLE_CUDA_GRAPHS=0`，TorchTitan `wrap_fwd_bwd_with_cuda_graph` 捕获 forward_backward，日志 `Recorded CUDA graph forward_backward`）。所需三处修复：
  1. `FIXED_ATTN_METADATA=1`：`create_varlen_metadata_for_document` 传入 `padding_mask/max_num_documents/max_context_length`，`cu_seq_q` 固定 shape（不修时报 input 4 shape 12→8 变化）。
  2. `MOE_REORDER=compile`：固定 shape stable reorder。
  3. `MOE_LINEAR=dense`：绕过 `torch._grouped_mm` 的 CPU 拷贝阻断。
- **GraphTrainer**：调研了上游 GraphTrainer 全步 FX 追踪路径，需要专用 `GraphTrainerDeepSeekV41Model.Config` + 清空 local_compile_regions + 固定 metadata + reference gather_attn（fused autograd 不可追踪）+ 全参数 autograd 覆盖，且 `gather_attn`/indexer/SparseIndexerLoss 需可追踪改造；本轮未切换到 GraphTrainer（内置 CUDA Graph 路径已经覆盖同样目标），作为后续路径保留。

### 2.5 整块编译加速（分析 + 策略修复）

根因（详见下方）：
1. `_apply_compile_v4_1` 对所有 inductor + 非 RoundRobin 路由强制 `fullgraph=False`，即使 EP=1 无 all-to-all；graph break 使每个 block 的 `self` 成为 ID_MATCH 对象，40 个 block 各自重编译而非共享 6 个 role 图。
2. 8 rank 各起默认最多 32 个 inductor 编译线程（Pod 32 CPU 严重超卖）。
3. gather_attn 自定义 autograd 在 fullgraph 下报 duplicate tensor input；`do_not_emit_runtime_assertions=True` 掩盖了数据相关路由问题。

已做修复：`scripts/patch_v41_cuda_runtime.py` 增加 `parallelize.py` patch，使 EP=1（`ep_mesh is None`）保持 `fullgraph=True`（仅在 EP>1 且存在 AllToAll 时降级）；`scripts/run_train_v41_fused_8gpu.sh` 默认 `TORCHINDUCTOR_COMPILE_THREADS=2`。**未重新跑 40 层整块编译计时**：先前 base40 block_compile 首步 >200 s（且 4 层 wide4 >300 s），且 fused gather_attn 仍是 fullgraph 阻断；因此最终路径不依赖整块编译，改用 kernel 融合 + 局部编译 + CUDA Graph 达到 2.1× 加速。进一步需要 functional role block（参数显式传入共享 6 张图）+ 将 gather_attn 包成 custom_op。

## 3. 最终 1 分钟运行与相对基线

命令等价于 `bash scripts/run_train_v41_fused_8gpu.sh`（`TRAIN_STEPS=93 LOG_FREQ=1 MHC_BACKEND=tile MHC_PRENORM=deepgemm MOE_GATE=tile MOE_REORDER=compile MOE_LINEAR=dense FIXED_ATTN_METADATA=1 DISABLE_CUDA_GRAPHS=0 V41_ATTN_IMPL=fused MICROBATCH_MULT=4 LR_DECAY_RATIO=0 ...`）。

- 窗口：`2026-12-26 17:10:28.216 → 17:11:28.835` = **60.619 s**，93 步，6,094,848 global tokens；
- 首步 21.277 s（含局部编译缓存加载/首步优化的 9.3s），步 2 0.85 s，步 3 CUDA Graph 捕获 1.6 s，步 4+ 重放中位 **384.18 ms**；
- loss **10.84550 → 2.72976**（min 2.70461 @64），grad_norm 2.4491→0.3276，显存 11.19 GiB；
- 对比：同模型/数据/LR 的 baseline（MB1，62.114 s）loss 2.85308；上一轮 opt compiled MB4（62.636 s）loss 2.76429；本轮在 60.6 s 内 loss 更低（2.72976），且同 48 步耗时 43.647 s（上一轮 62.636 s）。

## 4. 已知失败/边界

- CUDA Graph 未开启前的辅助尝试：`COMPILE_MODE=reduce-overhead` 因 HcPre/HcPost 每步 80 次调用输出被覆盖失败；MB=6 病理慢（~6.9 s/step），MB=8 OOM（上一轮已记录），仍使用 MB=4。
- `torch._grouped_mm` CUDA Graph 不可捕获（unpinned CPU→CUDA copy）；dense masked 替换是工程 workaround，不是真正的 grouped kernel；其计算量约为原始稀疏 MoE 的 4× routed FLOPs，仍低于硬件峰值（dense 等效 ~8.9%）。
- DeepGEMM 构建需完整 CUTLASS include（旧包只有部分头文件）；构建产物与 JIT cache 必须在 Pod 内持久化/预热；冷启动局部编译仍约 115–150 s（本轮 step1 约 21 s 是热缓存加载+首步）。
- 未完成：正式 GraphTrainer 路径、完整 Attention/Indexer 自定义融合 kernel、DeepGEMM masked grouped MoE 替换 dense workaround、40 层整块编译新计时（block_compile 策略已修复但未验证；预计仍需处理 gather_attn 追踪）。
- 数值等价是 bf16/tf32 舍入级（48 步最大相对 0.364%），不是 bitwise；如需 bitwise 需关闭 Triton FP fusion/使用 eager numerics 模式并逐算子对齐。

## 5. 证据文件

- `summary_final_fused_1min.json` / `metrics_final_fused_1min.csv`、`v41f_fused_base40_8gpu_1min_93steps.log`、`structured_logs_rank0_final_fused.jsonl`、`job_config_final_fused.json`
- `summary_equiv_48steps.json` / `metrics_equiv_48steps.csv`、`v41f_fused_base40_8gpu_equiv_48steps.log`、`structured_logs_rank0_equiv48.jsonl`、`job_config_equiv48.json`、`fusion_equiv_48.json`
- `verify_tile_mhc.txt`、`verify_tile_moe.txt`、`verify_tile_mhc_dg.txt`（单元/数值验证输出）
- `profile_tile_mhc_rank0_trace.json.gz`（Tile mHC 非 Graph profile）、`profile_cuda_graph_dense_dg_rank0_trace.json.gz`（CUDA Graph+dense+DeepGEMM profile）
- `v41f_tile_mhc_mb4_8steps.log`、`v41f_fused_cg_dg_logfreq10_10steps.log`
- `sweep_kernel_fusion.csv`：baseline → previous opt → Tile mHC → MoE gate/reorder → dense grouped → CUDA Graph → DeepGEMM 逐步消融

## 6. 复现前提

Pod 内需要：`/work/repo`（本仓库）、`/work/torchtitan-npu` 已由 `scripts/patch_v41_cuda_runtime.py` 打 shim（含 fused attention + fullgraph 策略 patch）、`/work/venv`（torch 2.15.0+cu132、torchtitan 0.4.0、attn-gym 0.0.17、tilelang 0.1.16、deep_gemm 2.8.2+local）、`/work/TileKernels`、`/work/dg_jit_cache`、`/work/inductor_cache`、`/work/triton_cache`、`/work/.tilelang`（或 HOME 下 TileLang cache）；新 Pod 冷启动需要先预热一轮编译/DeepGEMM JIT。脚本：`scripts/run_train_v41_fused_8gpu.sh`。
