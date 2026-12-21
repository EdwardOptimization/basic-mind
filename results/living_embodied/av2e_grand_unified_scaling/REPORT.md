# AV-2e 研究报告：双通路组合皮层彻底打穿 `0.63` 死记硬背天花板（`328 B` 婴儿大一统 `AV-StreamDNA`）

> **核心突破（32 颗全新封存盲种 `9801..9832`，本地原生 C++17 FP64 `verify.py` 退出码 `0`，`448/448` 逐位一致）**：
> 1. **彻底打穿 `0.63` 死记硬背天花板**：**`D_ATP_Dual`（`328 B`）** 在 4 个零样本未见 `4×4` 组合上跃升至 **`0.781`**，大幅碾压无 ATP 整体死记臂 `A`（`0.548`, **`+0.233`**, $p_{\text{Holm}}=2.37\times 10^{-8}$）和有 ATP 整体臂 `B`（`0.441`, **`+0.341`**, $p_{\text{Holm}}=1.21\times 10^{-8}$），比 `AV-2c` 理论近邻上限（`0.63`）高出 `+0.151`！
> 2. **ATP × 双通路的真智能涌现（省一半能量、少 2.8 倍微柱，泛化反超！）**：`A` 臂靠 `15.6` 根微柱死记硬背（`ATP = 0.306`），未见组合仅 `0.548`；而 `D_ATP_Dual` 在乘法 ATP 压力下仅招募 **`5.5` 根微柱**，将运行态 ATP **砍半至 `0.159`（`−48.1%`**, $p_{\text{Holm}}=1.21\times 10^{-8}$），同时实现 `0.781` 零样本组合泛化与 **`90.6%` `>1` 未知静音（`ood_amp = 0.0297`）**！
> 3. **单基因统一多项核心具身能力**：同一份 `328 B` 基因同时实现 `82.1%` Block-1 防覆盖保留、`99.94%` 2D 主动凝视、**声带受伤零标签自愈 `0.669 → 0.821`（`+0.152`**, $p_{\text{Holm}}=1.21\times 10^{-8}$）、**双智能体零分词器连续语音对话 `85.9%`（`cos = 0.858`**, $p_{\text{Holm}}=2.98\times 10^{-8}$ 创历史新高）与 `6×6` 12 未见组合 `0.672`（胜 `B` `+0.193`, $p_{\text{Holm}}=1.21\times 10^{-8}$）。
> 4. **诚实边界发现**：因 `D_ATP_Dual` 在 `4×4` 强组合世界 + ATP 压力下把 `theta_grow` 演化得偏高（只长 `5.5` 柱），零样本迁移到 64 概念纯随机终身流 `life64` 时只长出 `8.6` 柱（掌握 `14.3/64`，仍大幅胜过 `B` 的 `2.0–4.3/64`，但未能随 `cap=8→128` 持续增加柱数）；而在纯非组合多概念环境演化出的 `AV-2c`（`304 B`）则实现了 `8→16→32→64` 单调扩柱至 `37` 柱。此外 `D` 在单次曝光梦境增益上略平（`0.437→0.436`，而 `A`/`B` 分别为 `+0.174`/`+0.252`），这恰恰印证了外层演化压力决定内层权衡，需要在下一阶段（`AV-4` 幼儿园深度皮层）将多概念容量压力与深度分层直接写入外层。

---

## 一、核心盲考总表（32 颗盲种 `9801..9832`，原生 FP64）

| 实验臂 | 字节 | 适应度 | B1 防覆盖 | B2 已见 | **4 零样本未见** | `>1` OOD 静音 | 主动凝视 | 声带受伤自愈 | 2-Agent 对话 | 总 ATP ↓ | 微柱数 | `6×6` 未见 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_NoATP_Holistic` | 316 B | 7.253 | 0.879 | 0.905 | 0.548 | 96.9% | 1.000 | 0.687→0.830 | — | 0.306 | 15.6 | — |
| `B_ATP_Holistic` | 316 B | 4.961 | 0.612 | 0.563 | 0.441 | 89.1% | 1.000 | 0.664→0.715 | 43.0% | 0.318 | 15.9 | 0.479 |
| `C_NoATP_Dual` | 328 B | 4.357 | 0.523 | 0.521 | 0.406 | 31.3% | 1.000 | 0.435→0.507 | — | 0.127 | 10.5 | — |
| **`D_ATP_Dual`** | **328 B** | **7.053** | **0.821** | **0.873** | **0.781** | **90.6%** | **0.999** | **0.669→0.821** | **85.9%** | **0.159** | **5.5** | **0.672** |

## 二、独立工程审计

- `verify.py` 退出码 **`0`**：`448/448` 原生 C++17 FP64 逐位复演一致（`max_diff = 0.00e+00`），静默梦境 `dream_max_u = 0.0`；
- 48 组通道置换最大误差 `≤ 1.67e-16`；100,000 次奇对称/零漂移 `0.0`；`cap = 128` 极限容量单拍延迟 `p99 = 0.0135 ms`；GPU FP32 vs CPU FP64 最大偏差 `≤ 1.26e-6`。

## 三、交付物

- 六面板高清图：[av2e_grand_unified_scaling.png](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2e_grand_unified_scaling/figures/av2e_grand_unified_scaling.png)
- 汇总与检验：[summary.json](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2e_grand_unified_scaling/results/summary.json) · [paired_holm.csv](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2e_grand_unified_scaling/results/paired_holm.csv) · [audit.json](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2e_grand_unified_scaling/results/audit.json)
- 源码与校验：[av2e_core.hpp](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2e_grand_unified_scaling/av2e_core.hpp) · [verify.py](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2e_grand_unified_scaling/verify.py) · [checksums.sha256](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2e_grand_unified_scaling/checksums.sha256)
