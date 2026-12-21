# AV-2d 诊断报告：双通路原型初验与两个精确暴露的架构缺陷

> **复核状态**：独立本地原生 C++17 FP64 `verify.py` 退出码 **`0`**（`448/448` 逐位一致 `max_diff=0.00e+00`，梦境严格静默 `dream_max_u=0.0`，`48` 置换 `< 1.11e-16`，`cap=128` 延迟 `p99 = 0.0128 ms`）。

## 一、已验证的正面突破（仅凭 `1.16` 根微柱！）

即使受限于 `theta_grow` 过高导致微柱几乎未生长（`active_cols = 1.16`），双通路臂 **`D_ATP_Dual` (`328 B`)** 依然展现出惊人的组合与具身信号（15/26 Holm 显著）：
- 仅用 **`1.0` 根微柱** 在 `6×6` 网格 12 个零样本未见组合上即达到 **`0.682`**（已超越 `AV-2c` 64 微柱的 `0.657`）；
- `>1` OOD 静音率回升至 **`81.3%`**（`ood_amp = 0.0687`）；
- 突发声带受伤自愈显著生效：**`0.620 → 0.790`**（`+0.170`, $p_{\text{Holm}}=1.40\times 10^{-8}$）；
- 严格静默潜意识梦境显著生效：**`0.398 → 0.512`**（`+0.115`, $p_{\text{Holm}}=0.0136$, `max_u=0.0`）；
- 零分词器双智能体连续语音对话跃升至 **`81.3%`**（`cos = 0.826`, $p_{\text{Holm}}=1.21\times 10^{-8}$）；
- 2D 主动凝视精度 **`1.000`**，总运行态 ATP 降至 `0.117`。

## 二、精确暴露的两处设计缺陷（立即在 `AV-2e` 外科手术修复）

1. **加性凝视白嫖项导致 `B_ATP_Holistic` 石头坍缩**：`skill_raw` 中无条件加了 `+ 0.5 * gaze_acuity`，导致 `B` 臂完全不发声（`seen=0.0`）仅靠盯住物体即可白嫖 `0.50` 适应度与 `0.013` 超低 ATP。修复：改为乘性 `0.5 * seen_mean * gaze_acuity`（静音石头 `fitness ≡ 0.0`）。
2. **`theta_grow` 上界 (`1.30`) 超出 `f_vis` 空间直径，锁死了微柱生长 (`active_cols = 1.0`)**：`0.35 * symlog(...)` 空间内两概念平方距离约 `0.25–0.85`，导致演化把 `theta_grow` 推高后彻底关闭了神经发生，使 `life64` 在 `cap = 8 → 128` 全部停在 `1.0` 柱，也拖低了纯社交微笑 (`0.385`) 与静默梦境 (`0.512`)。修复：将 `theta_grow` 收缩至物理有效区间 `[0.06, 0.55]`，同时在纯情景梦境期保护慢速语义树突 `W_dend` 免受单次情景覆盖。

完整数据见 [summary.json](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2d_unified_grand_streamdna/results/summary.json) · [paired_holm.csv](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2d_unified_grand_streamdna/results/paired_holm.csv) · [av2d_unified_grand_streamdna.png](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av2d_unified_grand_streamdna/figures/av2d_unified_grand_streamdna.png)。
