# `basic-mind` 收口焦点与核心基线（`2026-12-26`）

**当前状态**　本仓已完成技术报告 [`paper/embodied_self_healing_and_inner_speech.md`](../../paper/embodied_self_healing_and_inner_speech.md)（[PDF](../../paper/embodied_self_healing_and_inner_speech.pdf)）与全部 `Gen 1–Gen 5`、`Living Cerebellum`、`BodyDNA`、`AV/Omni` 里程碑封存（CI 全绿，当前保持封版停驻）。

## 一、四大已核验核心实证（原生 C++17 FP64 盲考 + 全局 Holm 校正）

1. **共享主干 3D 零重训皮层扩容与 `24-DoF` 灵巧手全三轴操控（`256 B`，[扩容与灵巧手报告](../../docs/LIVING_EMBODIED_ZERO_RETRAIN_SCALING.zh-CN.md)）**：
   - 常开共享运动主干 + 零出生残差 `LocalGate` 微柱（`TrunkRes-Local`）根治了平铺全零微柱的“从零重学走路”冷启惩罚，将纯读回忆较 `S2-S0 C16` 拉升 **`54×`（`0.0029 → 0.1543`）**，并在 36 态非线性 3D MuJoCo 全流（`M_train=24`）实现跨 `M = 8 → 16 → 32` 连续显著扩容（未见 `12-DoF Hex12 D32 > D8` $p=1.69\times 10^{-6}$；18 进化未见向子集实现 `D64 > D32` 外推 $p=9.46\times 10^{-4}$，全流 `D64` 回至 `0.0407`、全局门 `C64` 升至 `0.0575`）。
   - 同一 `256 B` 架构在未见 **`24-DoF Hand24 × 90 g`** 重球上实现全三轴均衡在手转球 **`K = 0.3107`（严格通过率 `30.58%`，禁塑 `NoPlastic = 0.000`）**。
2. **统一 `6–24 DoF` 足手基因 `BodyDNA` 与 `30 s` 真断肢在线自愈破壁（`288–352 B`，[Stage 3 身体线报告](../../docs/LIVING_EMBODIED_STAGE3_BODY_MIRROR.zh-CN.md)）**：
   - 拆除 RBF 原型、NLMS、CPG 正弦与姿态基元 `PRIMS` 后，`288 B B1`（`160 B L_phi` 预演化种子热启动、第 26 代解冻）依靠可塑脊髓底座首次在全局 Holm 校正下击穿 `30 s` 真实断腿（`F_sever ≡ 0 N·m`）在线自愈差中差（`Quad8 A/B` $p=0.0296/0.0197$，**未见 `12-DoF Hex12` $p=0.00415/5.02\times 10^{-5}$**）。
   - `304 B B3b` 以同一二进制同时驱动三具多足体（`Hex12` 直立 `100%`）与灵巧手（`Hand16 / 未见 Hand24×90g` 获 **`2.91× / 2.61×`** `L_phi` 镜像增益，$p_{\text{Holm}}=0.00116$）；`352 B B4b` 实现尾 2 秒稳态 **`0.47–1.36 mm/s` 死刹**（全 3 秒含减速 RMS `152–171 mm/s`）、`52 mm` 下蹲、指令净跃起（$p_{\text{Holm}}<0.001$）与 `10°` 陡坡提速 `+79%..+189%`。
3. **零动作标签跨形态与 `4×` 跨尺度模仿（`252–256 B`，[去拐杖与模仿报告](../../docs/LIVING_EMBODIED_DEEP_DECRUTCH_AND_IMITATION.zh-CN.md)）**：
   - 学生仅观测教师宏观相对运动 `[vx, vy, 0.2ωz]`（经首拍去直流 Receptor AGC），在 `0.5× / 1.0× / 2.0×` 尺度与未见 `Hex12` 上显著击败错配示范安慰剂（$p_{\text{Holm}} \le 5.49\times 10^{-6}$）。
4. **无分词器 `16 kHz` 连续发声、共享空气轮流说话与静默内心独白（`400–552 B`，[AV 发育报告](../../docs/AV_STREAMDNA_DEVELOPMENTAL_MILESTONE.zh-CN.md)）**：
   - 随机正交 10 肌 `16 kHz` Klatt 声道 + 24 梅尔耳蜗实现 6 音节纯视觉命名 `100%` 与未见 `C×V` 复述 `0.942–0.955`（`AV-8`）；源码零状态机令牌下由共享空气掩蔽自发涌现轮流对话 `0.048 → 0.998`（`Omni-7`）；外显静默（$u_{\text{throat}}\equiv 0$）闭环内心自评判在未见 `3.5 s` 延迟环达 `66.7%` 且中年新长微柱零样本接入默念 `51.6% vs 3.9%`（`Omni-9`）；单一未分化皮层预注册 `cap = 4,096 vs 16` 获 `4.4×` 准确率与 `6.0×–12.6×` 少样本提速（有效段 `8→64`，`Omni-10/11`）。

## 二、向配套仓库的清晰交接

本仓 C++ 解释器仍保留约 900 行领域宏解剖通路（脊髓、皮层微柱、声道回声线分立），且合并 `V1/A1` 暴露 `-13.5 pp` 跨模态串扰税。**“100% 撤除宏解剖解释器、仅留纯两胞无向图 + 单一能量守恒与完备长流 $\mu$P 演化”** 在配套仓 [`streamdna`](https://github.com/EdwardOptimization/streamdna) 深入展开。
