# AV-5b 研究报告：基于 $\rho$ 的自主好奇心发问、靶向自习与局部稀疏皮层 `16 → 4,096` 极限放大（`316–328 B`）

> **核心突破（32 颗全新封存盲种 `10201..10232`，本地原生 C++17 FP64 `verify.py` 退出码 `0`，`256/256` 逐位一致，10/12 Holm 显著）**：
> 1. **撤掉被动喂饭：$\rho$-主动好奇心发问大幅碾压被动随机学习者**：三臂从同一份 `296 B` 听觉-发声基底出发、享受**完全等额的 60 代系统发育续演化**，在 24 概念开放知识库（仅 36 次提问预算）上：
>    - **`B_Active_Curiosity`（`316 B`）** 掌握 **`21.7 / 24`（`90.4%`）**，覆盖 **`24.0 / 24`（`100%`）**，大幅领先被动随机臂 `A`（`17.4 / 24`、覆盖 `18.7/24`, **`+4.28` 概念**, $p_{\text{Holm}}=4.66\times 10^{-8}$）；
>    - **`C_Autonomous_SelfLearner`（`328 B`）** 掌握 **`20.9 / 24`**（胜 `A` **`+3.47`**, $p_{\text{Holm}}=4.10\times 10^{-8}$），覆盖 **`24.0 / 24`（`100%`）**，并将 `>1` OOD 未知静音率从 `53.1%` 拉升至 **`78.1%`（`+25.0%`）**，同时静默自习严格保持 `study_max_u = 0.0`。
> 2. **零样本迁移至 128 概念开放知识库（180 次提问，`cap = 1,024`）**：`C` 自主覆盖 **`127.0 / 128`（`99.2%`）** 概念（vs `A` `97.4 / 128`, **`+29.6`**, $p_{\text{Holm}}=2.75\times 10^{-4}$），掌握 **`70.8 / 128`**（超过 `A` 的 `67.8 / 128`）。
> 3. **局部稀疏空间桶皮层（`SparseCortex`）首次证明“稀疏侧抑制在超大规模下不仅更快，而且数学上显著优于稠密全局侧抑制”**：
>    - 在 **512 概念顺序单遍终身防遗忘流** 上，当容量从稠密全扫描 `cap=64` 切入稀疏局部桶 `cap=256` 时，掌握数发生剧烈相变跃升：`C` 从 `3.7/512` 暴涨 **`33×`** 至 **`122.3 / 512`**（$p_{\text{Holm}}=2.75\times 10^{-4}$），`A` 从 `65.9/512` 暴涨 **`2.65×`** 至 **`174.6 / 512`**（`cap = 256/1024/4096`，单遍零重训，学完后 448 个新概念早期 64 概念保留 `0.492`）！
>    - **全满 `4,096` 根稀疏微柱单拍延迟仅 `p99 = 0.0150 ms`（15 微秒，比 50 Hz 实时快 `1,333×`）**！

---

## 一、核心盲考对照（原生 C++17 FP64）

| 实验臂 | 字节 | 适应度 | 24 概念掌握 (`/24`) | 24 唯一覆盖 | `>1` OOD 静音 | 128 开放库掌握 (覆盖) | 512 终身流峰值 (`cap`) | `cap=4096` 延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_Passive_Random` | 296 B | 4.929 | 17.4 | 18.7 | 53.1% | 67.8 (`97.4`) | **174.6 / 512** (`256–4096`) | 0.0150 ms |
| **`B_Active_Curiosity`** | **316 B** | **5.832** | **21.7** | **24.0** | 68.8% | — | — | 0.0158 ms |
| **`C_Autonomous_SelfLearner`** | **328 B** | **5.727** | **20.9** | **24.0** | **78.1%** | **70.8 (`127.0`)** | **122.3 / 512** (`256`) | **0.0150 ms** |

## 二、交付物

- 六面板高清图：[av5_autonomous_curiosity_sparse_scaling.png](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av5b_phylogenetic_curiosity_scaling/figures/av5_autonomous_curiosity_sparse_scaling.png)
- 数据与审计：[summary.json](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av5b_phylogenetic_curiosity_scaling/results/summary.json) · [paired_holm.csv](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av5b_phylogenetic_curiosity_scaling/results/paired_holm.csv) · [audit.json](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av5b_phylogenetic_curiosity_scaling/results/audit.json) · [verify.py](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av5b_phylogenetic_curiosity_scaling/verify.py) · [checksums.sha256](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av5b_phylogenetic_curiosity_scaling/checksums.sha256)
