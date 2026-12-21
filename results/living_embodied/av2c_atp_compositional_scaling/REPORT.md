# AV-2c 研究报告：运行态 ATP 代谢压力、选择性子空间感受野与 `cap = 8 → 16 → 32 → 64` 持续 Scaling Up

> **核心结论（实事求是）**：
> 1. **持续 Scaling Up 完整跑通（17/22 Holm 显著）**：固定同一份 `< 304 B` 冻结数字 DNA（仅在 `cap=12` 演化），零样本将微柱上限连续放大至 `cap = 8 → 16 → 32 → 64` 后，在 **36 概念顺序终身防遗忘流** 上掌握概念数严格单调跃升 **`8.4 → 12.8 → 23.7 → 25.9 / 36`**（每档跨越均达 $p_{\text{Holm}} \le 1.59\times 10^{-5}$），早期 12 概念防覆盖保留率从 `0.424` 升至 `0.683`，微柱数自发停在 `37.0`（对应 36 个概念）。
> 2. **防石头乘法 ATP 显著节能且增强防遗忘**：`Mult-ATP` 主效应显著降低总运行态 ATP（`−0.0326`, $p_{\text{Holm}}=1.02\times 10^{-8}$）和突触改写 ATP（`−0.0128`, $p_{\text{Holm}}=1.02\times 10^{-8}$），同时零石头坍缩，反而轻微提升 `skill_raw`（`4.26 → 4.31`）与 Block-1 防覆盖保留（`0.856 → 0.877`）。
> 3. **关键负结果与数学诊断（为什么纯 ATP 还不够逼出组合智能）**：在 `4×4` 因子化组合考场的 4 个零样本未见组合上，四臂全部卡在 **`0.625–0.645`**（`Subspace_Main` $p_{\text{Holm}}=0.651$、`ATP_Main` $p_{\text{Holm}}=0.651$，均不显著），且 `D` 臂的 $\beta_{k,j}$ 各向异性仅 `0.0044`。**数学原因已彻底定位**：当单一整体微柱池拥有足够容量（`cap=12` 对应 12 个已见组合）时，演化会为每个已见组合各长出一根专用死记微柱（`active_cols = 12.0`），单根微柱内方差 $e_j^2 \approx 0$ 导致无监督 ARD 无法分化，未见组合 `(s0, c0)` 只能平均 6 个单因子近邻，在解析上严格缩水为 `[A0/3, B0/3]`（理论上限 $\approx 0.63$）。同时，为讨好未见组合而被拉宽的整体感受野也把 `>1` OOD 静音率拖低至 `0.38–0.53`。这直接催生了下一轮 **`AV-2d` 双通路皮层（锐利髓鞘微柱 + 认知熟悉度门控局部树突组合通路）**。

---

## 一、实验设计与独立审计

- **预注册协议**：[LOCK.initial.md](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2c_atp_compositional_scaling/LOCK.initial.md) · [LOCK.md](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2c_atp_compositional_scaling/LOCK.md)
- **算力与隔离**：全量 `409,600` 条生命演化运行于 Google Colab `NVIDIA L4`（`79.7 s` 演化，总计 `116.0 s`），全程未触碰本机 RTX 5080。
- **独立本地原生 C++17 FP64 复核（`verify.py` 退出码 `0`）**：
  - `384/384` 条盲考生命（32 颗封存盲种 `9501..9532` × 4 主臂 + 8 组 Scaling 臂）逐位一致（`max_diff = 0.00e+00`）；
  - 48 组随机通道置换最大误差 `≤ 2.22e-16`；100,000 次奇函数/零漂移误差 `0.0`；
  - `cap=64` 大容量单拍推理延迟 `p99 = 0.0041–0.0058 ms`（**< 6 微秒**）；GPU FP32 vs CPU FP64 最大偏差 `≤ 6.42e-7`。

---

## 二、核心盲考数据（32 颗全新封存盲种，原生 FP64）

### 1. `2×2` 析因对照（`cap=12`，`4×4` 顺序两批组合世界）

| 实验臂 | DNA 字节 | 适应度 | 原始技能 | Block-1 防覆盖保留 | Block-2 已见匹配 | 4 零样本未见组合 | `>1` OOD 静音 | 总 ATP ↓ | 改写 ATP ↓ | 微柱数 | $\beta_{k,j}$ 各向异性 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoATP_Iso` | 296 B | 4.263 | 4.263 | 0.856 | 0.842 | 0.645 | 37.5% | 0.325 | 0.046 | 11.97 | 0.0000 |
| `B_ATP_Iso` | 296 B | 3.903 | 4.283 | 0.863 | 0.843 | 0.629 | 50.0% | **0.278** | 0.039 | 11.97 | 0.0000 |
| `C_NoATP_Subspace` | 304 B | 4.258 | 4.258 | 0.861 | 0.835 | 0.625 | 53.1% | 0.316 | 0.052 | 11.88 | 0.0205 |
| `D_ATP_Subspace` | 304 B | 3.900 | **4.307** | **0.877** | 0.835 | 0.630 | 53.1% | 0.298 | **0.034** | 12.00 | 0.0044 |

### 2. 持续 Scaling Up 盲考（固定同一份冻结 DNA，`cap = 8 → 16 → 32 → 64`）

| 臂 & 容量 | 36 概念掌握数 (`/36`) | 36 概念均分 | 早期 12 概念防遗忘 | 实际生长微柱数 | `6×6` 已见 (24) | `6×6` 零样本未见 (12) |
|---|---:|---:|---:|---:|---:|---:|
| `D_Scale_Cap8` (304 B) | 8.41 | 0.410 | 0.424 | 8.0 | 0.589 | 0.550 |
| `D_Scale_Cap16` (304 B) | 12.81 | 0.515 | 0.608 | 16.0 | 0.722 | 0.626 |
| `D_Scale_Cap32` (304 B) | 23.66 | 0.688 | 0.682 | 32.0 | 0.766 | 0.657 |
| **`D_Scale_Cap64` (304 B)** | **25.91** | **0.722** | **0.683** | **37.0** | **0.765** | **0.657** |
| `B_Scale_Cap64` (296 B) | 22.47 | 0.677 | 0.625 | 34.7 | 0.756 | 0.648 |

- **显著性亮点（[paired_holm.csv](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2c_atp_compositional_scaling/results/paired_holm.csv)）**：
  - `D_64_vs_8`：`+17.5` 个掌握概念（$p_{\text{Holm}}=1.02\times 10^{-8}$），早期 12 概念保留 `+0.258`（$p_{\text{Holm}}=1.02\times 10^{-8}$），`6×6` 未见组合 `+0.107`（$p_{\text{Holm}}=8.85\times 10^{-8}$）；
  - `D_64_vs_32`：仍显著 `+2.25` 个掌握概念（$p_{\text{Holm}}=1.59\times 10^{-5}$）；
  - `D64_vs_B64`：在 36 概念终身流上，`D` 比 `B` 多掌握 **`+3.44` 个概念**（$p_{\text{Holm}}=4.02\times 10^{-7}$）。

---

## 三、交付物

- 六面板高清科研图：[av2c_atp_compositional_scaling.png](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2c_atp_compositional_scaling/figures/av2c_atp_compositional_scaling.png)
- 汇总与审计：[summary.json](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2c_atp_compositional_scaling/results/summary.json) · [audit.json](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2c_atp_compositional_scaling/results/audit.json) · [paired_holm.csv](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2c_atp_compositional_scaling/results/paired_holm.csv)
- 核心代码与复核：[av2c_core.hpp](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2c_atp_compositional_scaling/av2c_core.hpp) · [verify.py](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2c_atp_compositional_scaling/verify.py) · [checksums.sha256](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2c_atp_compositional_scaling/checksums.sha256)
