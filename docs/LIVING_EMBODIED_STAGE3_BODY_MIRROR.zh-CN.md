# Milestone #9｜Stage-3 统一身体线：从零 RBF 脊髓奠基到跨 6–24 DoF 本地 `L_phi` 运动镜像与零模板高动态底盘 (`S3-B0 → S3-B1 → B1 → B2/B2b → B3/B3b → B4/B4b`)

本里程碑完整归档 **9 项预注册、独立重编译原生 C++17 FP64 (`cone=1`) 逐位复现且 `sha256sum -c` 100% 通过的真实 3D MuJoCo 4.2.0 身体线研究**（`S3-B0`, `S3-B1`, `B1`, `B2`, `B2b`, `B3`, `B3b`, `B4`, `B4b`；所有 9 项归档完整保留 `checksums.sha256` 全部条目，零删减、零篡改，两项 Gate 0 诚实停驻实验 `B2` / `B3` 与两项早期探索阴性 `S3-B0` / `S3-B1` 原样留存）。

---

## 一、核心科学主线与演进脉络

本批实验全面切换外层进化为 **`PGPE-ClipUp` + 两阶段生物系统发育**（每臂 `3` 个独立进化种子 `101 / 202 / 303`，摆脱单种子局限），坚持 **零 CPG 正弦公式、零步态/抓握基元 (`PRIMS`)、零 RBF、零 Softmax、零 NLMS、零在线反传、零权重传输、零外部标量奖励 `v`、零形态/关节 ID（48 组随机通道置换误差严格 `0.0`）**，用同一份极简 `288–304 B` 不可变身体 DNA（`BodyDNA`）打通多足（`6 / 8 / 12 DoF`）与灵巧手（`16 / 20 / 24 DoF`）：

1. **`S3-B0` & `S3-B1`｜剥离皮层与脊髓：极简 96 B 零 CPG 跨形态脊髓奠基**
   - [`S3-B0`](../results/living_embodied/s3b0_isomorphic_streamblock_3d/REPORT.md)（`608 B`，45.4 min，4,320 条原生盲测轨迹，`verify.py` exit `0`，88/88 SHA-256）：将同构 `StreamBlock` 直接耦合至 6–12 DoF 执行器，诚实证伪了“1.3 秒童年接地 + 高维节点扰动直连 1,024 突触 + 奖励瘫痪门控”的耦合方案（3 条同构线均自发长出泄漏率梯度，但延迟召回 `K ≈ 0`）。
   - [`S3-B1`](../results/living_embodied/s3b1_isomorphic_streamblock_3d/REPORT.md)（`616 B`，66.4 min，4,320 条盲测轨迹，`verify.py` exit `0`，105/105 SHA-256）：引入**低维通道同构脊髓（每关节仅 10 个零出生局部突触 + 零 CPG 公式 `2×2 MicroRNN`）**，仅凭 36 秒零突触出生摸索即在真实 3D MuJoCo 学会全向行走：`Quad8 K = 0.1301`（`X 90.3 mm/s, Y 48.0 mm/s, Yaw 0.252 rad/s`）、`Crawler6 K = 0.0932`，**零重训迁移至未见 12-DoF `Hex12` 反而跃升至 `K = 0.1763`（直立率 `99.8%`）**；同时清晰定位了皮层侧的直流冲刷与加法童年漏洞，据此明确划分身体线专注低层物理控制。

2. **`B1`｜正式突破真实 30 秒断腿在线自愈墙（`F_sever ≡ 0 N·m`）与 `288 B` 本地 `L_phi` 镜像**
   - [`B1`](../results/living_embodied/s3_body_b1_lphi_mirror/REPORT.md)（`288 B`，45.5 min，450 次 PGPE 更新，6,240 条原生轨迹，`verify.py` exit `0`，98/98 SHA-256）：将纯零拐杖演化出的 `160 B` SiLU 局部突触细胞 `L_phi` 接入身体线（`A · Spinal-3F` vs `B · Mirror-Body`，每臂 3 独立种子）。
   - **突破 #1（30 秒真实断腿显著在线自愈）**：`Quad8` 与未见 12-DoF `Hex12` 上，可塑组相对受伤冻结组（`NoHeal`）的差中差（DiD）**首次显著通过全局 Holm 校正**：`Quad8` `A +0.0127 (p=0.0296)` / `B +0.0121 (p=0.0197)`，**未见 `Hex12`** `A +0.0241 (p=0.00415)` / `B +0.0224 (p=5.02×10⁻⁵)`，全部断驱子步力矩严格全零。
   - **突破 #2（镜像方向精度与 `2.5×` 重载）**：`B` 显著提高 `Quad8`（`cos6: 0.495 → 0.581, p=0.00050`）与未见 `Hex12`（`cos6: 0.490 → 0.582, p=0.00014`；严格六向通过率 `46.5% → 52.6%, p=0.0455`）的方向精度，关镜像 `MirrorOff` 后三体 `K` 全部骤跌（`p ≤ 2.25×10⁻⁷`）；未见 `2.5×` 躯干重载零重训保持稳健；同时暴露纯静态 `W_fwd · lag` 无法预测周期步态净速度（`fwd_r ≈ 0.003`）及纯腿进化对 `Hand16/24` 零样本迁移较弱（`K ≈ 0.01–0.02`）。

3. **`B2 → B2b`｜相位+做功前向镜像与 6–24 DoF 足手四体统一共进化**
   - [`B2`](../results/living_embodied/s3_body_b2_unified_legs_hands/REPORT.md)（Gate 0 诚实停驻，`verify.py` exit `2`，62/62 SHA-256）：用 10 分钟预检即验证 4D 相位+载荷前向镜像使 `Quad8` 第 0 代 `fwd_r` 跃升 ~80×（`0.003 → 0.240`，24/32 检出受控断腿惊奇 `+0.116`），并精准抓出 20-DoF `Hand20` 归一化失配与限位力污染问题，未浪费 GPU 算力。
   - [`B2b`](../results/living_embodied/s3_body_b2b_unified_legs_hands/REPORT.md)（`288 B`，33.17 min，450 代，9,216 条原生轨迹，248.8 亿次断驱子步全零，`verify.py` exit `0`，209/209 SHA-256）：修正 `pred = sorted(u)*iu` 跨自由度对齐与 `dq·lag` 机械功率项后，同一份 `288 B` 基因在 `Quad8 + Crawler6 + Hand16球 + Hand20圆角方块` 四体同步进化。`Mirror-Body-v2 (B)` 在 **`Hand16 球`（`0.0502 → 0.1040`, `2.07×`, `p_Holm = 0.0483`）** 与 **未见 `Hand24 × 90g 球`（`0.0298 → 0.0682`, `2.29×`, `p_Holm = 0.0081`, 3/3 种子全胜）** 显著超越 `A`，7/8 身体受控切断惊奇转正（`Quad8 +0.296, Crawler6 +0.532, 球16 +0.148`），并精准暴露第 26 代 `σ=0.28` 粗暴解冻悬崖与线性读出导致的 Z 轴集中现象。

4. **`B3 → B3b`｜有界接触+姿态门控非线性 `304 B` 统一 `BodyDNA` × 温和 Hox 解冻（100 代）**
   - [`B3`](../results/living_embodied/s3_body_b3_contact_gated_mirror/REPORT.md)（Gate 0 6 分钟停驻，`verify_gate0.py` exit `0`，62/62 SHA-256）：在 6 分钟内捕获无界 Welford 姿态 z-score 冲爆 `Hand20` 前向范数 `iu` 的 1 行数学问题（`fwd_r 0.080 → 0.011`）。
   - [`B3b`](../results/living_embodied/s3_body_b3b_contact_gated_mirror/REPORT.md)（`304 B`，42.63 min，600 代 / 1,843,200 训练生命，331.8 亿次训练 + 4,608 万次盲考断驱子步全零，9,216 条原生 FP64 轨迹逐位复现，`verify.py` exit `0`，204/204 SHA-256）：对本地乘法本体量统一加生物 `tanh` 饱和，配合第 26 代 `σ_phi = 0.03` 温和解冻，**彻底消除第 26 代悬崖**（`B` 臂 100 代全程领先 `A` 臂 `~1.6×`），`Hand20` 初始 `fwd_r` 恢复至 `0.0903`：
     - **`Hand16 球体`**：`0.0356 → 0.1036`（**`2.91×`**, **`p_Holm = 0.00116`**，3/3 种子全胜，关镜像跌 `-90%`）；
     - **未见 24-DoF `Hand24 × 90g 球体`**：`0.0260 → 0.0678`（**`2.61×`**, **`p_Holm = 0.00116`**，3/3 种子全胜，关镜像跌 `-90%`）；
     - **同一份 `304 B` 二进制同步驱动三足体**：`Quad8 (U=99.3%, cos6=0.636)`、`Crawler6 (U=98.2%, cos6=0.559)`、**未见 12-DoF `Hex12 (U=100.0%, cos6=0.631, K=0.0238 > A 0.0208)`** 及 `2.5×` 未见重载；
     - **诚实物理边界**：手部增益仍集中于 `±Z` 轴（`+Z 0.192 / -Z 0.417`），4 秒/轴短接地与单子空间读出未能拉起 `±X/±Y`（严格通过率 `0%`），圆角方块受 90° 静态重力势垒（`ω ≈ 0`）限制翻面率仍为 `0%`，8 项断驱 DiD 未检出臂间显著差。

5. **`B4 → B4b`｜零 `PRIMS` 高动态多足物理底盘收口（`320–352 B`，跨 `6–12 DoF` 跑/刹/蹲/跃/爬陡坡）**
   - [`B4`](../results/living_embodied/s3_body_b4_high_dynamic_chassis/REPORT.md)（`320 B`，38.7 min，600 代，5,184 条原生轨迹，`verify.py` exit `0`，178/178 SHA-256）：用无速度上限的尺度不变相对超速驱动 `(z · s_raw) / s_env` 替代提前饱和的逐通道 `x / rms(x)`，并扩展为连续 5D 物理意图 `[vx, vy, wz, crouch, leap]`（零模式开关、零 `Q_SIT / Q_CROUCH / Q_LAUNCH` 模板）。`B` 臂逆向镜像相关飙升至 **`inv_r = 0.67–0.71`**，在三具身体上均自主长出 **`51–56 mm` 稳态下蹲**与 **`28–32 mm` 直立落地跃升**（超 `A` 臂 `4×–800×`，6 项对比全部 **`p_Holm < 10⁻⁶`**），六向平衡速度较 `B3b` 提升 `+44%–+76%`（`Quad8 46.5 / Crawler6 36.1 / 未见 Hex12 40.3 mm/s`，`cos6 = 0.69–0.74`），同时暴露 `stop_rms = 159–189 mm/s` 制动抖动与 `10°` 坡 / `2.5×` 重载直立率下滑。
   - [`B4b`](../results/living_embodied/s3_body_b4b_chassis_closure/REPORT.md)（`352 B`，44.2 min，600 代，5,760 条原生轨迹，冻结后最大脑误差 `2.90×10⁻⁷`，`verify.py` exit `0`，185/185 SHA-256）：升级为双路零 CPG `2×2 MicroRNN`（`±2.5` 极限环区间）+ 无量纲躯干倾角反射 `(g_x, g_y)` + 尾 2 秒严厉制动选择压 + 跃起中性意图配对对照：
     - **制动尾 2 秒狂降 `134×–402×`**：`Quad8 1.36 mm/s`、`Crawler6 0.47 mm/s`、**未见 `Hex12 0.55 mm/s`**（1 秒减速后彻底刹死）；
     - **全向提速与单向破百**：`Crawler6` X 均速 **`130.69 mm/s`（单向峰值 `224.3 mm/s`, A `250.9 mm/s`）**、`Quad8` `69.62 mm/s`、未见 `Hex12` `58.94 mm/s`（`K = 43.46 mm/s`）；
     - **指令触发跃升因果证实**：在保留 `51.5–53.0 mm` 下蹲与 `26.0–34.6 mm` 抬升的基础上，相对配对中性意图 `z=0` 额外净抬升 **`+2.97 至 +5.92 mm`**（三体均 **`p_Holm < 0.001`**）；
     - **未见 `10°` 陡坡速度翻倍至近 3 倍**：`Quad8 33.21 (+79%)`、`Crawler6 24.96 (+111%)`、**未见 `Hex12 31.53 mm/s (+189%)`**，直立率升至 `65.6%–69.0%`；前向镜像 `fwd_r` 同步跃升 `2.1×–4.7×` 至 **`0.23–0.28`**（`inv_r = 0.68–0.72`）；
     - **诚实保留边界**：`Quad8/Hex12` 尚未达六向 `100 mm/s`、首秒制动残速 `263–296 mm/s`、`Quad8/Hex12` 重载直立率约 `44%–51%`、本轮断腿 DiD 三体为正（`+1.26 / +5.07 / +2.34`）但未过 72 项 Holm。

---

## 二、9 项实验总表与独立复验清单

| 实验 | DNA 载荷 | 演化规模 / 耗时 | 核心结论 | 复验与清单 |
|---|---:|---:|---|---|
| [`S3-B0`](../results/living_embodied/s3b0_isomorphic_streamblock_3d/REPORT.md) | `608 B` | 9 线 × 60G / 45.4 min | 诚实阴性：1.3s 童年过短 + 1,024 维扰动方差 + 瘫痪门控 | `verify.py` exit `0` · 88/88 SHA-256 |
| [`S3-B1`](../results/living_embodied/s3b1_isomorphic_streamblock_3d/REPORT.md) | `616 B` | 9 线 × 60G / 66.4 min | **96 B 零 CPG 脊髓大捷**：`Quad8 0.130 / Crawler6 0.093 / 未见 Hex12 0.176`；皮层延迟受 `Rzz` 直流冲毁 | `verify.py` exit `0` · 105/105 SHA-256 |
| [`B1`](../results/living_embodied/s3_body_b1_lphi_mirror/REPORT.md) | `288 B` | 6 线 × 75G / 45.5 min | **破 30s 真实断腿自愈墙**（`Quad8 p=.020 / Hex12 p=5.0e-5`）；`B` 显著提准 `Hex12 cos6 0.582 / 52.6%` | `verify.py` exit `0` · 98/98 SHA-256 |
| [`B2`](../results/living_embodied/s3_body_b2_unified_legs_hands/REPORT.md) | `288 B` | Gate 0 停驻 / ~10 min | 4D 相位+载荷前向镜像使 `Quad8` 初始 `fwd_r` 升 ~80×（`0.240`, 24/32 检出断腿）；按门禁停驻 | `verify.py` exit `2` · 62/62 SHA-256 |
| [`B2b`](../results/living_embodied/s3_body_b2b_unified_legs_hands/REPORT.md) | `288 B` | 6 线 × 75G / 33.2 min | 同一 `288 B` 驱动四体；`B` 在 `Hand16 球 (2.07×, p=.048)` 与未见 `Hand24 90g 球 (2.29×, p=.0081)` 显著胜出 | `verify.py` exit `0` · 209/209 SHA-256 |
| [`B3`](../results/living_embodied/s3_body_b3_contact_gated_mirror/REPORT.md) | `304 B` | Gate 0 停驻 / ~6 min | 6 分钟捕获无界姿态 z-score 冲爆 `Hand20 iu`（`0.011`），其余工程门全绿 | `verify_gate0.py` exit `0` · 62/62 SHA-256 |
| [`B3b`](../results/living_embodied/s3_body_b3b_contact_gated_mirror/REPORT.md) | `304 B` | 6 线 × 100G / 42.6 min | 消除第 26 代悬崖；`B` 在 `Hand16 (2.91×)` 与未见 `Hand24 90g (2.61×)` 均达 **`p=.00116`**，同步驱动未见 `Hex12 (U=100%, cos6=0.631)` | `verify.py` exit `0` · 204/204 SHA-256 |
| [`B4`](../results/living_embodied/s3_body_b4_high_dynamic_chassis/REPORT.md) | `320 B` | 6 线 × 100G / 38.7 min | **零模板蹲跃突破 (`p<10⁻⁶`)**：`inv_r=0.71`，三体蹲低 `51–56 mm` / 抬升 `28–32 mm`，速度较 `B3b` 升 `+44%–+76%` | `verify.py` exit `0` · 178/178 SHA-256 |
| [`B4b`](../results/living_embodied/s3_body_b4b_chassis_closure/REPORT.md) | `352 B` | 6 线 × 100G / 44.2 min | **底盘收口**：尾 2s 制动压至 `0.47–1.36 mm/s`、`Crawler6` X 均速 `130.7`（峰 `250.9`）、指令净抬升 `p<0.001`、10° 陡坡速度 `+79%–+189%`、`fwd_r 0.23–0.28` | `verify.py` exit `0` · 185/185 SHA-256 |
