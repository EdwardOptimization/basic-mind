# Omni-7 预注册实验锁定（LOCK.initial.md）— 物理听觉回声线 + 零先验涌现“先听后说” + 无状态机连续皮层

## 1. 科学假说与第一性原理分层（严格区分“物理规律”与“场景/行为涌现”）
直接吸收用户核心洞见与 `Omni-4 / 5 / 6` 实证分界线：
- **物理/神经生物规律（保留）**：声音进入大脑听觉皮层后沿轴突延迟线自然留存约 `600 ms`（`D_ECHO = 30` 帧连续传播的 `echo_line[30][24]`——**零读写指针、零 `echo_write / echo_len / echo_read`、零模式开关**，每 20 ms 无条件向前传播一帧！）。
- **场景交互（环境侧，不写死进大脑）**：照顾者说完一个音节自然停顿（真实社交场景），盲考同时测试快（`360 ms`）与慢（`600 ms`）未见语速。
- **彻底删除大脑内部全部宏观状态机与时钟（`verify.py` 10 项源码硬审计 `0/10` 违规）**：
  - `struct OmniField7` 内部 **0 处 `speaking_cycle`、0 处 `echo_imitate_mode`、0 处 `inner_thinking`、0 处 `inner_hops_done`、0 处 `echo_write`、0 处 `echo_len`、0 处 `echo_read`、0 处 `phase_tick`、0 处 `T_SYL`、0 处 `T_REF`**！
- **两套从纯 `mu = 0.0`（零符号先验）自由演化的涌现行为门控**：
  1. **涌现“先听后说”轮流门控 `w_listen[3]`（`[bias, ext_e, tap_e]`）**：不再硬编码 `if (ext_sound_now) u_out = 0;`！达尔文演化必须在共享空气声学后果下**自己演化出“对方出声时闭嘴静听（`w_listen[1] < 0`）、回声到达时开口模仿（`w_listen[2] > 0`）”**，连轮流机制本身都变成涌现行为！
  2. **涌现多跳静默思考门控 `w_loop[3]`（`[bias, next_fam, rehearse_fatigue]`）**：结合连续准备电位 `v_ready`（Bereitschaftspotential）、跨模态除式侧抑制 `v_now / (1 + 16||a_trace||^2)`、演化神经疲劳 `fatigue_rate` 与黄金 ATP 窗口（`0.32 * direct_hops + 0.14 * chain_hops`），在第 46 代零符号先验唤醒后自由演化出精准自主多跳静默思考（`think_max_u ≡ 0.0`）。

## 2. 严格三组对照与固定预算
- `A_Flat_EmergentTurn` (`arm=0`, `416 B`): 物理听觉回声线 + 零先验演化 `w_listen` + 扁平视觉（无内语自环）
- `B_EmergentTurn_NoLoop` (`arm=1`, `448 B`): 物理听觉回声线 + 零先验演化 `w_listen` + 同构 `V1/A1` + 跨模态侧抑制（无内语自环）
- `C_Omni7_Full_Emergent` (`arm=2`, `472 B`): 完整 `Omni-7`（`B` + 31D 速度感知 NLMS + 伴随放电自听校准 + 零先验演化静默内环 `w_loop`）
- **预算与盲考**：本地 16 核 CPU OpenMP（`CUDA_VISIBLE_DEVICES=""` 严守不动本机 RTX 5080），`2` 独立复现 × `125` 代 × `160` 种群 × `4` 训练种子 = `480,000` 生命；`16` 验证种子（`10031..10046`）；`32` 盲考种子（`12701..12732`）经 C++17 FP64 独立复演，12 项 Wilcoxon + Holm-Bonferroni 检验。

## 3. 通过硬门禁
- `verify.py EXIT 0`（`96/96` 比特一致，`max_diff < 1e-9`），10 项状态机/时钟/指针禁用词源码硬审计 **`0/10` 违规**；`perm48 < 1e-12`，`odd100k == 0.0`，`zero100k == 0.0`，`think_max_u == 0.0`，`p99(4096) < 0.05 ms`。
- 关键检验：① `w_listen` 从 `[0,0,0]` 自发演化出 **先听后说**（`turn_listen_prob << turn_echo_prob`）+ `~0.94` 零样本 `360/600 ms` 变速回声；② `w_loop` 从 `[0,0,0]` 自发演化出 **多跳静默思考**（`C_vs_B_ChainAcc`、`C_Adapt_ChainGtDir` Holm 显著）；③ `100%` 零开关 OOD 静默。
