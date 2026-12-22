# Omni-6 预注册实验锁定（LOCK.initial.md）— 大瘦身：真无状态机连续统一皮层场

## 1. 科学假说与大瘦身硬边界（回应外部 Review 第 3 点：彻底拆掉 700 行认知状态机骨架！）
在永久保持拐杖 #1（零 `if(OOD)/if(think)/rho`）、拐杖 #2（零音频切窗、零 `if(use_a_bus)`）与拐杖 #3（零 `phase_tick`、零 `T_SYL`、零 `if(inner_hops_done)`）全部切除的基础上，**`Omni-6` 发动架构大瘦身——彻底删除 `OmniBrain` 内全部宏观布尔状态机与外挂缓存**：
1. **零状态机与零缓存源码硬审计（`verify.py` 自动断言）**：`struct OmniField6` 内部
   - **0 处 `speaking_cycle`**、**0 处 `echo_imitate_mode`**、**0 处 `inner_thinking`**、**0 处 `inner_hops_done`**；
   - **0 处 `echo_mem` / `echo_ring` 外挂回声录像缓存**；
   - **0 处 `internal_reset_phase()` 硬复位函数**；
   - **0 处 `phase_tick` / `T_SYL` 整数时钟**；
   - 整个 `OmniField6` 核心动力学缩减为单一无早退（zero early-return）的 50 Hz 连续微分方程步进 `step()`！
2. **四大纯连续物理替代机制**：
   - **连续伴随放电声源分离（Real-Time Efference-Copy Cancellation）**：每帧计算 `ear_ext[b] = max(0, ear_24[b] - aud_pred[b])`，用连续实时听觉跟随（Real-Time Shadowing）直接取代 `echo_mem` 录像回放与 `echo_imitate_mode` 布尔开关，天然兼容任意语速（`360 ms / 480 ms / 600 ms`）！
   - **连续声学包络谷触发工作记忆吸收**：以 `offset_drive = max(0, aud_slow_e - aud_fast_e)` 连续平滑更新听觉工作记忆 `a_wm`，无状态机切换、无时钟下标；
   - **连续跨模态除式侧抑制**：`v_adapt = v_now / (1 + 16 * ||a_wm||^2)`，无硬开关；
   - **单一连续喉咙门控神经场（Single Continuous Throat-Release Gate `g_voice`）**：`w_voice[4]` 从纯 `mu = 0.0`（零符号先验）自由演化，根据 `[1, max_act, chain_fam, adapt_level]` 连续决定抑喉默念（`u_out = 0`）还是张口发声（`u_out = g_voice * u_intent`）！

## 2. 严格三组对照与固定预算
- `A_Flat_Stateless` (`arm=0`, `400 B`): 无状态机连续场 + 扁平视觉 + 无自发内语循环
- `B_Stateless_NoInnerLoop` (`arm=1`, `432 B`): 无状态机连续场 + 同构 `V1/A1 OmniSheetL1` + 连续跨模态总线 + 涌现 Go/NoGo（关闭内语自环）
- `C_Omni6_Stateless_Field` (`arm=2`, `456 B`): 完整无状态机统一皮层场（`B` + 31D 速度感知前向 NLMS + 连续内语自环 + 纯涌现连续喉咙门控 `w_voice`，第 46 代零符号先验唤醒 `w_voice`）
- **预算与盲考**：本地 16 核 CPU OpenMP（`CUDA_VISIBLE_DEVICES=""` 严守不动本机 RTX 5080），`2` 独立复现 × `115` 代 × `160` 种群 × `4` 训练种子 = `441,600` 生命；`16` 验证种子（`10011..10026`）；`32` 盲考种子（`12601..12632`）经 C++17 FP64 独立复演，12 项 Wilcoxon + Holm-Bonferroni 检验。

## 3. 通过硬门禁
- `verify.py EXIT 0`（`96/96` 比特一致，`max_diff < 1e-9`），源码无状态机审计全部 `0` 违规，`perm48 < 1e-12`，`odd100k == 0.0`，`zero100k == 0.0`，`p99(4096) < 0.05 ms`。
- 诚实检验：在**彻底拆除所有状态机与回声缓存**后，系统在（1）未见 9 像素平移 2D 视觉发声、（2）零样本变速（`360/600 ms`）实时听觉跟随、（3）无 `if(OOD)` 诚实静默、（4）无 `inner_thinking` 状态机的连续内语链式推理四项上的真实表现与诚实边界。
