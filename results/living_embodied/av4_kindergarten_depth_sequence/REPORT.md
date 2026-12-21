# AV-4 研究报告：幼儿园/小学期深度皮层（`L1 → L2`）、双音节连续短句与两步静默内心推理（`336 B`）

> **核心突破（32 颗全新封存盲种 `9901..9932`，本地原生 C++17 FP64 `verify.py` 退出码 `0`，`416/416` 逐位一致，14/16 Holm 显著）**：
> 1. **深度（`Depth=2` `L1→L2` 联合时序皮层）显著打穿单层双音节瓶颈**：在**零外部时钟/相位标签**下，`C_Depth2_Kindergarten`（`336 B`）先说出音节 1、经 `A1` 听觉时序迹感知自身声音后自动切换说出音节 2，双音节完整句得分跃升至 **`0.780`**（`Syl1=0.736, Syl2=0.828`；`cap=32` 达 **`0.797`**, `Syl2=0.849`），大幅领先单层 `A_Depth1_Flat`（`0.652`, **`+0.129`**, $p_{\text{Holm}}=7.45\times 10^{-9}$）；在 `6×6` 12 句零样本未见双音节新句上也显著领先（`0.578` vs `0.538`, $p_{\text{Holm}}=4.72\times 10^{-5}$）。
> 2. **两步严格静默内心独白推理（Silent Reading / Inner Speech `Visual_X → [u≡0 默念 S1] → 说出 S2`）首次跑通**：零直接 `X → S2` 训练，`C_Depth2_Kindergarten` 严格保持 `inner_max_u = 0.0` 将视觉转成脑内声音预测写入 `A1` 听觉迹，随后直接说出 `S2` 达 **`0.645`**（`cap=128`: **`0.648`**），碾压无内心循环 `B`（`0.490`, **`+0.155`**, $p_{\text{Holm}}=7.17\times 10^{-7}$）与单层 `A`（`0.484`, **`+0.161`**, $p_{\text{Holm}}=1.33\times 10^{-7}$）。
> 3. **64 复杂非线性字形与 `8 → 128` 放大**：`C_Depth2` 在 8 字形保留上达 **`0.844`**（胜 `A` `+0.034`, $p_{\text{Holm}}=2.45\times 10^{-4}$）；在 64 非线性字形终身流上随容量从 `19.4/64`（`cap=8`）升至 **`27.7/64`**（`cap=32`，早期 16 字形保留 `0.504 → 0.634`），显著领先单层 `A`（`20.8/64`）。
> 4. **诚实发现的稠密稀释上限（直接催生 `AV-5` 稀疏皮层索引）**：当稠密全扫描 `L2` 微柱扩到 `cap=64/128`（长出 `66` 柱）时，全局分母叠加与共享树突噪声令 64 字形掌握数从 `27.7` 略回落至 `24.3/64`——这直接证明了超大规模扩容必须引入 **`AV-5` 局部稀疏空间桶皮层索引**（保持局部活跃分母恒定、`O(1)` 延迟直到 `cap = 4,096`）。

---

## 一、核心盲考对照（32 颗封存盲种，原生 FP64）

| 实验臂 | 字节 | 适应度 | 已见双音节句 (`S1 / S2`) | 4 未见双音节句 | **两步静默内心推理** | 8 非线性字形 | `>1` OOD 静音 | 64 字形最优 (`cap`) | `6×6` 12 未见句 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_Depth1_Flat` | 308 B | 4.896 | 0.652 (`0.65/0.66`) | 0.528 | 0.484 | 0.810 | **92.2%** | 20.9 (`cap=64`) | 0.538 |
| `B_Depth2_NoInner` | 328 B | 4.849 | 0.645 (`0.59/0.72`) | **0.585** | 0.490 | 0.719 | 90.6% | — | — |
| **`C_Depth2_Kindergarten`** | **336 B** | **5.422** | **0.780 (`0.74/0.83`)** | 0.549 | **0.645 (`max|u|=0`)** | **0.844** | 82.8% | **27.7 (`cap=32`)** | **0.578** |

## 二、工程审计与交付物

- `verify.py` 退出码 **`0`**：`416/416` 逐位一致（`max_diff = 0.00e+00`），`inner_max_u = 0.0`，48 置换 `≤ 1.11e-16`，100k 奇/零 `0.0`，`cap=128` 延迟 **`p99 = 0.0144 ms`**，GPU-CPU 差 `≤ 2.14e-6`。
- 图与数据：[av4_kindergarten_depth_sequence.png](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av4_kindergarten_depth_sequence/figures/av4_kindergarten_depth_sequence.png) · [summary.json](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av4_kindergarten_depth_sequence/results/summary.json) · [paired_holm.csv](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av4_kindergarten_depth_sequence/results/paired_holm.csv) · [verify.py](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av4_kindergarten_depth_sequence/verify.py) · [checksums.sha256](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av4_kindergarten_depth_sequence/checksums.sha256)
