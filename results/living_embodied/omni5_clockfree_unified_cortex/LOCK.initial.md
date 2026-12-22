# Omni-5 预注册实验锁定（LOCK.initial.md）

## 1. 科学假说与“第三刀”拔拐杖清单（彻底拆除大脑内部整数时钟与定长音节节拍器）
在永久保持 **拐杖 #1**（零 `if(OOD)`、零 `if(think)`、零显式 `rho` 推理接入）与 **拐杖 #2**（零 `[0..9]/[10..22]` 手工音频切窗、零 `if(use_a_bus)` 模态切换）全部切除的基础上，**`Omni-5`** 砍下 **第三刀（Crutch #3）**：
1. **彻底删除 `OmniBrain5` 内部全部整数节拍时钟**：
   - 物理删除成员变量 `phase_tick`，大脑内部 **零 `phase_tick < 9`、零 `phase_tick >= T_SYL (24)`、零 `T_SYL` 常量依赖**！
   - **起音显著性（Onset Salience）**：由皮层微柱连续相位适应量 `phasic_salience = max(0, ak - adapt_a[k]) / (ak + 1e-4)` 实时驱动（零时间下标判断）。
   - **音节/默念周期自然终止**：发声与静默思考的周期完成不再由 `phase_tick >= 24` 触发，而是由大脑内部连续漏积分神经疲劳变量 `syl_fatigue += g.fatigue_rate * (1 - syl_fatigue)` 达到生理阈值 `0.92` 时自然切换——**`g.fatigue_rate` 由纯达尔文演化从 `mu = 0.0` 自主发现人类音节节律**（1 个额外 float32，总基因 `460 B`）！
   - **动态变长回声队列（Variable-Duration Echoic Loop）**：将定长 `echo_ring[24]` 替换为动态回声缓冲（最大 `48` 帧），回放长度完全由真实听到的照顾者语音起止决定，并在盲考中新增 **零样本变速人类音节回声测试（`360 ms` 快语速 + `600 ms` 慢语速未见音节）**！
2. **修复 Review 指出的 `if (inner_hops_done == 0)` 硬开关开倒车，并收紧代谢 ATP 惩罚**：
   - 将视觉适应改为纯连续无分支的 **跨模态侧抑制（Cross-Modal Divisive Inhibition）**：`v_adapt = v_now / (1 + 16 * ||a_trace||^2)`，彻底删除 `if (inner_hops_done == 0)` 硬开关（已写入 `verify.py` 源码硬审计）。
   - 将代谢惩罚提高到 `0.70 * direct_hops + 0.18 * chain_hops`（纯生物能量代价，零目标跳数监督），将 `Omni-4` 的 `3.30 / 0.86` 跳压向高效精准。

## 2. 严格三组对照与固定预算
- `A_Flat_ClockFree` (`arm=0`, `404 B`): 扁平视觉 + 无时钟连续疲劳 + 无内环
- `B_ClockFreeGo_NoLoop` (`arm=1`, `436 B`): 同构 `V1/A1` + 同步 24D 总线 + 无时钟连续疲劳 + 涌现 Go/NoGo（无内环）
- `C_Omni5_ClockFree_Full` (`arm=2`, `460 B`): 完整无时钟 `Omni-5`（`B` + 31D 速度感知 NLMS + 伴随放电自听校准 + 纯涌现静默内环，第 46 代零符号先验唤醒 `w_loop`）
- **预算与盲考**：本地 16 核 CPU OpenMP（`CUDA_VISIBLE_DEVICES=""` 严守不动本机 RTX 5080），`2` 独立复现 × `115` 代 × `160` 种群 × `4` 训练种子 = `441,600` 生命；`16` 验证种子（`9991..10006`）；`32` 盲考种子（`12501..12532`）经 C++17 FP64 独立复演，12 项 Wilcoxon + Holm-Bonferroni 检验。

## 3. 通过硬门禁
- `verify.py EXIT 0`（`96/96` 比特一致，`max_diff < 1e-9`），`perm48 < 1e-12`，`odd100k == 0.0`，`zero100k == 0.0`，`think_max_u == 0.0`，`p99(4096) < 0.05 ms`。
- 源码硬检查：`OmniBrain5` 结构体内 **零 `phase_tick`、零 `T_SYL`**；盲考新增 **零样本变速回声（快 `360 ms` / 慢 `600 ms`）**。
