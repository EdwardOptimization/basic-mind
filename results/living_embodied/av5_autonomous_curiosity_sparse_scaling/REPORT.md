# AV-5 初版诊断报告：局部稀疏皮层 `cap = 16 → 4,096`（`0.015 ms`）512 概念放大量产 + 好奇心冷启动陷阱定位

> **独立复核状态**：本地原生 C++17 FP64 `verify.py` 退出码 **`0`**（`256/256` 逐位一致 `max_diff = 0.00e+00`，`study_max_u = 0.0`，`48` 置换 `< 5.55e-17`，**`cap = 4,096` 全满稀疏微柱单拍延迟 `p99 = 0.0152 ms`（15 微秒，比 50 Hz 实时快 `1,313×`）**）。

## 一、两大硬发现

1. **重大工程与算法突破：`SparseCortex` 局部空间桶稀疏索引打通 `cap = 16 → 4,096` 与 512 概念终身流**：
   - `A_Passive_Random`（`296 B`）在 **512 概念顺序单遍终身流** 上随容量从 `88.9/512`（`cap=16`）$\to$ `91.1/512`（`cap=64`）跃升至 **`151.8/512`（`cap=256/1024/4096`，自发长出 `202` 根稀疏微柱，零重训）**；在 128 概念开放知识库上从 `30.8` 升至 **`57.8/128`**，单拍仅 **`0.0152 ms`**。
2. **精确发现“好奇心广度-深度冷启动陷阱”（立即在 `AV-5b` 走系统发育续演化解决）**：
   - 从纯随机 DNA 零起步演化时，`B` 和 `C` 的好奇心把 36 次提问均匀铺满 **`24.0/24`（`100%` 覆盖）** 与 **`128.0/128`（`100%` 覆盖）**（vs `A` 的 `18.0/24` 与 `97.0/128`, $p_{\text{Holm}}=5.59\times 10^{-9}$）；
   - 但演化第 1 代的随机突触单次曝光无法跨过 `0.65` 掌握阈值，导致 `B/C` 早期缺乏适应度梯度（直到 65 代才破冰），而 `A` 靠泊松随机连续抽中同一概念 3–4 次早早拿到梯度。
   - **真实生物演化解法（`AV-5b`）**：自然演化从不在演化前额叶好奇心时把听觉-发声皮层推倒重来；三臂从同一份已学会发声的 `296 B` 听觉-发声基底出发，在**完全等额的 60 代续演化预算**下公平对决！

完整数据：[summary.json](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av5_autonomous_curiosity_sparse_scaling/results/summary.json) · [paired_holm.csv](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av5_autonomous_curiosity_sparse_scaling/results/paired_holm.csv) · [av5_autonomous_curiosity_sparse_scaling.png](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av5_autonomous_curiosity_sparse_scaling/figures/av5_autonomous_curiosity_sparse_scaling.png)。
