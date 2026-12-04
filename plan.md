# MiCoGGUF 实现计划（Phase 1：纯量化硬件感知搜索与导出）

## 1. 目标与边界

### 1.1 核心目标
将 MiCo 生态的核心能力（`MiCoSearcher` 代理模型搜索、`MiCoProxy` 硬件延迟预测、`DimTransform` 降维映射、`MiCoLLMEval` 分布对齐评估）与 `llama.cpp` / **GGUF** 生态结合，构建一套 **硬件感知的混合精度 GGUF 自动量化工具链（Hardware-Aware Auto-GGUF）**：

- **首发目标模型**：**`Qwen/Qwen3-0.6B`**（28 层 GQA，`hidden_size=1024`，`head_dim=128`，含 `attn_q_norm`/`attn_k_norm` 与 `tie_word_embeddings=True`，所有线性层 `in_features ∈ {1024, 2048, 3072}` 均满足 256 对齐），随后扩展至 Llama-3.2 / Qwen2.5 / Qwen3-1.7B~4B。
- **首发目标硬件**：**NVIDIA CUDA（首要目标，本机 RTX 3080 `sm_86`，覆盖 MMVQ / MMQ / cuBLAS 路径）** 与 **x86 CPU（次要目标，AVX2/FMA）**。
- **输入**：HuggingFace 预训练因果语言模型 + 校准数据集 + 目标硬件延迟配置（Profile）+ 预算约束（目标文件大小 / BPW，或目标解码吞吐 `tok/s` / 首字延迟 TTFT）。
- **输出**：最优逐张量 `ggml_type` 混合量化方案（JSON 配方）以及 **100% 兼容原生 `llama.cpp` / Ollama / LM Studio** 的标准 `.gguf` 模型文件（无需修改一行 `llama.cpp` C/C++ 代码）。

### 1.2 阶段边界（Non-Goals for Phase 1）
- **暂不引入稀疏化 / 结构化剪枝**：第一阶段固定模型原始稠密张量形状，仅搜索权重的 `ggml_type` 分配（但在张量元数据抽象中预留形状字段，方便未来无缝接入 256-aligned `MiCoPruning`）。
- **不单独搜索激活位宽**：`llama.cpp` 运行时激活量化格式（`Q8_0` / `Q8_K` / `F32`）由权重 `ggml_type` 与硬件后端隐式绑定，搜索空间仅针对权重张量的 `ggml_type`。
- **暂不修改训练循环（纯 PTQ 搜索）**：聚焦免重训（Post-Training）快速搜索与导出。

---

## 2. 核心痛点与技术动机

现有 GGUF 混合量化方案（如 `llama-quantize` 内置的 `Q4_K_M` / `Q3_K_M` 静态启发式规则，或基于 `imatrix` 单层敏感度的贪心分配）存在两个明显盲区：

1. **硬件延迟盲区（BPW-速度倒挂现象）**
   - 社区普遍以平均位宽（BPW / 文件字节数）作为唯一效率指标，默认更低比特更快。
   - 实际上在不同硬件后端（x86 AVX2/AVX-512、ARM DotProd/i8mm、Apple Silicon Metal、CUDA MMQ）以及不同推理阶段（Prefill 计算受限 vs Decode 访存+解包受限）下，不同 `ggml_type` 的算子效率差异巨大：例如 `IQ*` 的码本查表开销、`Q5_K` 的高低位拆包开销，常导致低比特格式在真实硬件上反而比 `Q4_0` / `Q4_K` 甚至 `Q8_0` 更慢。
2. **跨层误差耦合盲区**
   - 静态层号规则（如“首尾 1/8 层与 `attn_v`、`ffn_down` 升至 `Q6_K`”）忽略了具体模型权重分布差异；单层独立敏感度排序则忽略了多层同时压至极低比特（如 `Q2_K` / `Q3_K`）时的非线性误差放大。

**MiCoGGUF 的解法**：以 `MiCoProxy` 精确刻画目标设备上的 `(Shape, ggml_type) -> (Prefill, Decode)` 真实耗时，以内存内高速伪量化 + FP16 Teacher KL 散度作为评估信号，通过 `MiCoSearcher` 在真实硬件预算边界附近搜索全局最优配比。

---

## 3. 目录与模块架构规划

代码全部内聚在 `ext/MiCoGGUF/` 下，通过复用主仓库的 `MiCoSearcher`、`MiCoProxy`、`MiCoLLMEval`、`DimTransform` 保持对主仓库零侵入：

```text
ext/MiCoGGUF/
├── __init__.py
├── README.md
├── plan.md
├── qtypes.py            # ggml_type 注册表：块大小、字节公式、对齐要求、物理特征编码
├── tensor_map.py        # HF 参数名 <-> GGUF 张量名映射、形状提取、合法候选类型过滤
├── fake_quant.py        # PyTorch/GPU 端高速 GGUF 块量化-反量化模拟（与 ggml 数值严格对齐）
├── evaluator.py         # GGUFEval：缓存 Teacher Logits，计算 KL/Top-K/PPL 与 Size/Latency 约束
├── dim_transform.py     # GGUF 搜索空间降维器（Block-wise / Role-wise / 敏感度分组）
├── searcher.py          # GGUFSearcher：继承 MiCoSearcher，支持逐维异构候选集与物理特征展开
├── profiler/
│   ├── __init__.py
│   ├── bench_runner.py  # 调用 llama-bench 采集目标硬件算子级与整网级 pp/tg 延迟数据
│   └── gguf_proxy.py    # 基于 MiCoProxy (LutProxy / LogXGB / TransferLearner) 预测延迟
├── exporter.py          # 生成 --tensor-type 参数并驱动 convert_hf_to_gguf + llama-quantize 导出校验
├── cli.py               # 统一命令行入口（profile / search / export / verify）
├── profiles/            # 预采集的典型端侧硬件延迟数据（CSV / JSON）
├── examples/            # 端到端搜索与对比实验脚本（对比官方 Q*_K_M 等）
└── tests/               # 单元测试（名称映射、对齐约束、伪量化精度、Proxy 误差、搜索闭环）
```

---

## 4. 关键模块详细设计

### 4.1 `ggml_type` 空间与硬件对齐过滤（`qtypes.py` & `tensor_map.py`）

1. **分批支持的量化类型**
   - **Tier 1（MVP 必选，无外部码本依赖）**：`F16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q5_0`, `Q4_K`, `Q4_0`, `Q3_K`, `Q2_K`。
   - **Tier 2（进阶扩展，非线性码本 + `imatrix`）**：`IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_XS`（需要重要性矩阵 `imatrix` 保护关键通道）。
2. **精确字节数计算与对齐硬约束**
   - 每个 `GGMLQuantSpec` 记录 `(name, ggml_type_id, block_size, type_size_bytes, is_kquant, is_iquant)`：
     - 基础量化（`Q4_0`: block=32, 18B；`Q5_0`: block=32, 22B；`Q8_0`: block=32, 34B）要求最内层维度 `K % 32 == 0`。
     - K-quants（`Q2_K`~`Q6_K`: super-block=256，字节数分别为 84 / 110 / 144 / 176 / 210B）要求 `K % 256 == 0`。
   - **杜绝静默回退**：`llama-quantize` 遇到维度不整除 256 的层会静默回退到 `Q8_0` 或 `F16`。`tensor_map.py` 在构建搜索空间时直接按张量 `in_features` 过滤出每个张量的合法集合 `choices_by_dim[i]`，保证搜索器的体积/延迟计算与最终导出的 `.gguf` **逐字节一致**。
3. **HF ↔ GGUF 张量映射与特殊层处理**
   - 复用 `gguf` 官方 Python 包（或内置映射表）处理 Llama / Qwen2 / Mistral / Gemma 等主流架构的命名转换（如 `model.layers.{i}.self_attn.q_proj.weight` → `blk.{i}.attn_q.weight`）。
   - `attn_norm` / `ffn_norm` / `output_norm`：固定 `F32`，不纳入搜索维度，但其字节数与固定耗时计入基础常量。
   - `token_embd.weight` 与 `output.weight`：
     - 若模型启用 `tie_word_embeddings=True`，在 GGUF 导出策略中明确处理是否解绑或仅搜索 `token_embd.weight`；
     - 默认限制候选集在较高精度档位（如 `{Q4_K, Q5_K, Q6_K, Q8_0}`），防止词表头尾崩塌。

---

### 4.2 内存内高速伪量化评估器（`fake_quant.py` & `evaluator.py`）

搜索阶段通常需要评估 50~150 个候选配置，**绝不能在搜索循环中落盘生成数 GB 的 `.gguf` 文件再拉起子进程**。

1. **与 `ggml` 严格对齐的 GPU 向量化 Fake-Quant（`fake_quant.py`）**
   - 将权重 reshape 为 `(-1, block_size)`（32 或 256），用纯 PyTorch 张量算子在 GPU 上按 `ggml` 的实际超块结构（super-block scale `d`、`dmin`、6-bit/4-bit 子块 scale 及非对称/对称量化步长）执行 `quantize -> dequantize`。
   - 支持两种内存策略以适配不同显存容量：
     - **Cached Dequant Bank（中小模型 0.5B~3B 极速模式）**：由于无剪枝、权重静态不变，每个层在有限的候选类型（如 6 种 `ggml_type`）下的量化结果是固定的！可在 CPU pinned memory 预计算（或按需 LRU 缓存）各层对应格式的量化态，评估新配置只需毫秒级拷贝覆盖；
     - **On-the-fly Hook（大模型 7B+ 省显存模式）**：保留一份 FP16 原始模型权重，通过 `forward_pre_hook` 在前向计算时动态对当前层权重做 GPU fake-dequant，单卡即可评估 7B/8B 模型。
   - 可选支持加载激活统计向量（对标 `llama-imatrix` 的 $\mathbb{E}[x^2]$），实现重要性加权的 K-quant / I-quant scale 求解。

2. **基于 Teacher 缓存的快速质量指标（`evaluator.py`）**
   - 对接主仓库 `MiCoLLMEval.py` 的思路，在 `GGUFEval` 初始化时跑一次 FP16 原模型，**缓存校准集（默认 32~64 条长度为 512 的序列）上的 FP16 Teacher Logits（或 Top-128 稀疏对数概率 + 剩余尾部概率质量，显存占用降低 99%）**。
   - **搜索目标函数（最大化）**：
     - 默认目标 `neg_kl`：$-\text{KL}(P_{\text{FP}} \parallel P_{\text{MPQ}})$。相比小样本 PPL，KL 散度信息密度高一个数量级，极难在小校准集上过拟合，且单次评估仅需一次前向传播（1B~3B 模型在单张 GPU 上约 0.3~1.5 秒/次）。
     - 备选目标：`top1_agreement`、`neg_ppl`（完整验证集困惑度，用于 Top-K 候选终审精评）。
   - **搜索约束函数（`constr`）**：
     - `size_bytes` / `bpw`：精确到 GGUF 头部 + 各张量对齐填充后的真实文件大小 / 平均每权重比特数；
     - `latency_tg`：由 `GGUFProxy` 预测的单 token 解码耗时（ms/tok，对应最小 `tok/s` 约束）；
     - `latency_pp`：由 `GGUFProxy` 预测的给定上下文长度（如 `pp512`）首字耗时（ms）；
     - `latency_e2e`：$\alpha \cdot T_{\text{pp}}(L_{\text{in}}) + N_{\text{out}} \cdot T_{\text{tg}}$ 端到端会话耗时。

---

### 4.3 面向类别空间的搜索器与降维（`searcher.py` & `dim_transform.py`）

主仓库当前 `main` 分支的 `MiCoSearcher` 默认假设搜索空间为 `[WQ_1..N, AQ_1..N]`（长度 `2 * n_layers`）且候选值为单调整数位宽。在 `ext/MiCoGGUF/searcher.py` 中通过继承 `MiCoSearcher` 实现 `GGUFSearcher` 做针对性适配：

1. **逐维异构候选集（`choices_by_dim`）**
   - 支持每个维度拥有独立的合法 `ggml_type` 列表（处理对齐限制与 Embedding/LM Head 特殊候选集）。
   - 实现适配异构空间的 `grid_sample_gguf`（包含全最高精度、全最低精度及单点扰动正交样本）与 `near_constr_sample_gguf`（在预算上限 `[1 - roi, 1.0] * budget` 窄带内做交叉变异采样）。

2. **类别变量的物理特征展开（重写 `feature_expand`）**
   - 避免直接将枚举编号（如 `Q4_0=2, Q4_K=3, IQ4_XS=4`）直接作为连续标量喂给 Random Forest / XGBoost / GP。
   - 对每个搜索维度 $i$ 选中的类型 $t_i$，提取结构化特征拼成回归器输入：
     $$f(i, t_i) = \big[\text{bpw}(t_i),\; \text{byte\_share}_i \cdot \text{bpw}(t_i),\; \hat{T}_{\text{tg}}(i, t_i),\; \hat{T}_{\text{pp}}(i, t_i),\; \text{sens}_i \cdot (16 - \text{bpw}(t_i))\big]$$
     其中 $\text{sens}_i$ 为初始化阶段可选测得的“单层独立降比特 KL 敏感度先验”（只需 $O(\text{dim})$ 或分组扫描一次，能极大加速前 20 轮收敛）。

3. **多粒度搜索空间变换（`dim_transform.py`）**
   针对 28~36 层 LLM（约 200~254 个线性张量），提供三种可插拔粒度：
   - **`RoleInBlockGroupTransform`（推荐默认，约 28~56 维）**：将全部 Transformer 层按深度均分为 $G$ 段（如 $G=4$ 或 $8$），每段内按 7 个子层角色（`attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up, ffn_down`）独立分配类型，外加 `token_embd` 和 `output`（总维度 $7G + 2$）。既保留了 `attn_v`/`ffn_down` 与 `attn_q`/`ffn_up` 的角色差异，又把搜索维度控制在 RF/BO 最擅长的 30~60 维区间。
   - **`BlockCoarseTransform`（超快模式，$L + 2$ 维）**：每层 1 个档位旋钮，快速跑通消融。
   - **`IdentityPerTensorTransform`（全自由度模式，$7L + 2$ 维）**：用于两阶段精调（先用分组空间搜 40 轮，再以最优解为中心展开到逐张量空间局部微调 30 轮）。

---

### 4.4 `llama.cpp` 硬件延迟代理模型（`profiler/`）

1. **自动算子基准采集（`profiler/bench_runner.py`）**
   - 提取目标模型去重后的线性层矩阵规格 `(out_features, in_features)`（例如 **`Qwen3-0.6B` 全网 196 个线性投影层实际只有 4 种唯一矩阵形状**：`[2048, 1024]`、`[1024, 1024]`、`[1024, 2048]`、`[3072, 1024]`、`[1024, 3072]` 外加 `[151936, 1024]` LM Head！）。
   - 直接调用 `llama.cpp` 内置的 **`test-backend-ops perf -o MUL_MAT -b CUDA0`**（以及 `-b CPU`）精准采集 `(N_out, N_in, batch_tokens, ggml_type)` 在 CUDA MMVQ/MMQ/cuBLAS 与 x86 CPU 上的真实算子耗时，并辅以 `llama-bench` 采集整网基线，保存至 `profiles/`。
   - 同时采集稠密形状网格数据集，支持训练跨模型通用的回归器。

2. **两级延迟预测器（`profiler/gguf_proxy.py`）**
   - **Mode A — Exact Shape LUT + Non-Linear Overhead Calibration（单模型超准模式）**：
     $$\hat{T}_{\text{total}}(x) = T_{\text{non\_matmul}} + \sum_{l=1}^{N} \text{LUT}\big(\text{shape}_l, x_l\big)$$
     其中 $T_{\text{non\_matmul}}$（Attention Score、KV Cache 读写、RMSNorm、RoPE 固定开销）通过跑 1 次全 `Q8_0` 整网 `llama-bench` 减去线性层 LUT 之和直接标定。预期整网延迟预测误差 **MAPE < 3%**。
   - **Mode B — Parametric `MiCoProxy`（跨模型通用模式）**：
     直接复用主仓库 `MiCoProxy.py` 中的 `LogXGBRegressor` 与 `TransferLearner`，输入特征 `[N_out, N_in, batch_tokens, bpw, block_size, bytes_total, is_kquant, is_iquant]`，支持未见过的模型结构直接预测，以及在新边缘设备上通过 20 个锚点快速迁移校准。

---

### 4.5 标准 GGUF 导出与闭环校验（`exporter.py`）

1. **基础 F16 GGUF 准备**：调用 `llama.cpp/convert_hf_to_gguf.py` 将 HF 模型转为未量化的 `F16`（或 `BF16`）基准 `.gguf`（缓存复用，只转一次）。
2. **精确逐张量量化导出**：将搜索得到的最优配置映射为 `llama-quantize` 的 `--tensor-type` 参数序列，例如：
   ```bash
   llama-quantize \
     --imatrix calib.imatrix \
     --tensor-type "^token_embd\.weight$=q6_k" \
     --tensor-type "^blk\.0\.attn_q\.weight$=q4_0" \
     --tensor-type "^blk\.0\.attn_v\.weight$=q6_k" \
     ... \
     model-f16.gguf model-mico-custom.gguf Q4_K_M
   ```
   （若命令行参数过长或需极致控制，亦支持通过 Python `gguf.GGUFReader` / `GGUFWriter` 直接重写量化张量块生成 `.gguf`）。
3. **导出后三重自检（`verify`）**：
   - 使用 `gguf.GGUFReader` 读取产出的 `.gguf`，断言每个张量的实际 `tensor_type` 与搜索配方 100% 匹配（无意外回退）；
   - 核对预测字节数与实际 `.gguf` 文件大小误差 < 0.5%；
   - 可选调用 `llama-perplexity` 与 `llama-bench` 输出实测 PPL 与实测 `pp`/`tg` `tok/s` 对比报告。

---

## 5. 分阶段实施路线图（Milestones）

### Milestone 1：基础映射与数值对齐的 Fake-Quant（第 1 步）
- [ ] 实现 `qtypes.py`：定义 Tier 1 全部 9 种 `ggml_type`（`F16, Q8_0, Q6_K, Q5_K, Q5_0, Q4_K, Q4_0, Q3_K, Q2_K`）的块规格、字节计算与对齐判断。
- [ ] 实现 `tensor_map.py`：打通 Llama / Qwen2 / SmolLM（HuggingFace）到 GGUF 张量名的映射与合法候选集生成。
- [ ] 实现 `fake_quant.py`：完成 Tier 1 块量化-反量化 PyTorch GPU 实现。
- [ ] **验收单测**：对随机高斯/真实 LLM 权重矩阵，对比 `fake_quant.py` 反量化结果与 `gguf` 官方参考实现 / `llama-quantize` 导出后再反量化的张量，确保相对误差 $< 10^{-3}$（量化舍入边界一致），且字节大小计算零偏差。

### Milestone 2：硬件延迟采集与 `GGUFProxy` 验证（第 2 步）
- [ ] 实现 `profiler/bench_runner.py` 与 `profiler/gguf_proxy.py`（对接 `MiCoProxy`）。
- [ ] 在首个目标平台（本机 CPU，及可选 GPU / 边缘设备）采集各 `ggml_type` 在 `pp512` 与 `tg128` 下的算子耗时，存入 `profiles/`。
- [ ] **验收指标**：产出 “BPW vs 真实推理延迟” 实测分析脚本与图表；在 10 组随机混合精度 `.gguf` 配置上验证 `GGUFProxy` 预测整网 `pp`/`tg` 延迟与 `llama-bench` 实测值的 **MAPE < 5%**。

### Milestone 3：`GGUFEval` 与 `GGUFSearcher` 搜索闭环（第 3 步）
- [ ] 实现 `evaluator.py`：支持校准集 Teacher Top-K Logits 缓存、`-KL` / `top1_agreement` / `PPL` 评估，以及 `bpw` / `size_bytes` / `latency_tg` / `latency_pp` 约束。
- [ ] 实现 `dim_transform.py` 与 `searcher.py`：支持 `RoleInBlockGroupTransform`、异构 `choices_by_dim` 采样与物理特征展开。
- [ ] **验收单测**：在小模型（如 `SmolLM-135M` 或 `Qwen2.5-0.5B`）上跑通 30 轮端到端搜索单测，验证搜索轨迹单调提升、严格满足体积或延迟硬约束。

### Milestone 4：一键导出器与主流端侧模型对比实验（第 4 步）
- [ ] 实现 `exporter.py` 与 `cli.py`，打通 `HF -> Search -> GGUF -> llama-bench / llama-perplexity` 全自动流水线。
- [ ] 在代表性端侧模型（`TinyLlama-1.1B`、`Llama-3.2-1B/3B`、`Qwen2.5-1.5B/3B`）与多个压缩比预算（如 ~3.0 bpw、~3.5 bpw、~4.5 bpw 以及固定 `tok/s` 延迟预算）下开展系统对比：
  - **Baselines**：`llama-quantize` 官方静态配比（`Q2_K`, `Q3_K_S/M/L`, `Q4_0`, `Q4_K_S/M`, `Q5_K_M`）+ 基于单层 KL/`imatrix` 敏感度的贪心分配（Greedy Sensitivity Baseline）。
- [ ] **验收指标**：
  1. 在**相同真实解码/预填充延迟**下，取得显著更低的 WikiText-2 PPL 与更高的下游任务精度；
  2. 在**相同 PPL 损失上限**下，实测端到端推理速度优于官方固定配比 GGUF。

### Milestone 5：进阶扩展（可选后续迭代）
- [ ] 引入 `imatrix` 重要性加权伪量化与 Tier 2 非线性 `IQ*` 类型（`IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ2_XS`）。
- [ ] 支持 CPU + GPU 异构卸载协同搜索（联合输出 `ggml_type` 与 `llama.cpp -ot` 张量设备放置策略）。
- [ ] Phase 2 接口衔接：接入 256-aligned `MiCoPruning` 实现“结构化剪枝 + GGUF 混合量化”联合搜索。

---

## 6. 外部依赖与环境准备

- **Python 依赖**（按需安装，保持轻量）：
  - 主仓库已有：`torch`, `transformers`, `numpy`, `scikit-learn`, `xgboost`, `botorch`, `tqdm`
  - 新增依赖：`gguf>=0.10.0`（用于 GGUF 头部/张量读写与官方块结构参考）
- **C++ 工具链依赖**（用于 Milestone 2 实机 Profiling 与 Milestone 4 导出校验）：
  - 本地编译或预编译的 `llama.cpp` 可执行文件：`llama-quantize`、`llama-bench`、`llama-perplexity`（可选 `llama-imatrix`）及 `convert_hf_to_gguf.py`，通过环境变量 `LLAMA_CPP_DIR` 或命令行参数指定路径；未安装 `llama.cpp` 时，纯 Python 搜索核心与内置 `profiles/` 离线延迟代理仍可独立运行和通过全部单元测试。
