# Continuous Audio-Visual `AV-StreamDNA`（`AV-1 → AV-2e → AV-3 活体载体 → AV-4 幼儿园 → AV-5/5b 稀疏放大 → AV-6/6b/6d System-2 多步推理`）里程碑总览

> **核心理念**：不靠文字、不靠分词器（Zero Tokenizer）、不靠 Softmax、不靠冻结预训练权重、不靠反向传播——以 **~296–388 字节** 的演化局部可塑性数字 DNA（`AV-StreamDNA`），直接接入无量纲连续视听流（摄像头像素 + 连续耳蜗音频 + 连续声道合成），沿生物发育路径（**婴儿 → 真实像素/16 kHz WAV 活体载体 → 幼儿园深度皮层 → 自主好奇心与 `cap = 4,096` 稀疏皮层 → 零冻结从零共同演化的 System-2 多步推理、关系工作记忆与反事实回溯**）逐级推进。
> **严格复核纪律**：全部 13 项研究均具备预注册锁（`LOCK.initial.md` / `LOCK.md`）、32 颗独立封存盲种、Holm 校正精确检验、以及本地原生 C++17 FP64 `verify.py` 逐位复演（退出码 **`0`**、`max_diff = 0.00e+00`、`48` 通道置换 `< 3.33e-16`、静默梦境/内心独白/回溯严格 `max |u| = 0.0`、`checksums.sha256` 全通过）。

---

## 一、全 13 项实验发育路线与核心实测总表

| 阶段 | 目录与报告 | 净 DNA 载荷 | 核心机制突破 | 原生 FP64 盲考关键实测 |
|---|---|---:|---|---|
| **婴儿 1：`AV-1`** | [`av1_audiovisual_streamdna`](../results/living_embodied/av1_audiovisual_streamdna/REPORT.md) | `296 B` | **去 Softmax（`Divisive-ε0` 侧抑制）+ 0 微柱出生 + $\rho_k$ 髓鞘防覆盖锁** | 命名 `0.929`（cos `0.987`）；**`>1` 未知静音 `100.0% (64/64)`**（vs Softmax `26.6%`）；三区 `AUROC = 1.000 / 0.922`；连续学习保留 `94.6%`（2×2 交互 `+0.687`）；声带受伤自愈 `0.509 → 0.724`（`55/90` Holm，`256/256` 逐位一致） |
| **婴儿 2：`AV-2` / `AV-2b`** | [`av2b_complete_streamdna`](../results/living_embodied/av2b_complete_streamdna/REPORT.md) | `312 B` | **无电机 2D 主动软件中央凹凝视 + 看护人微笑正反馈（200 ms 延迟 `e_soc`）+ 严格静默潜意识梦境 + 双智能体零分词器语音对话** | 主动凝视 `99.5%`；**纯微笑零音频示范学会 `0.807`**；**纯静默梦境（`u≡0`）`0.570 → 0.814`（`+0.244`）**；**双不同随机声道连续对话 `75.0%`**（cos `0.899`, vs 伪对照 `25%`）（`20/22` Holm，`288/288` 逐位一致） |
| **婴儿 3：`AV-2c`** | [`av2c_atp_compositional_scaling`](../results/living_embodied/av2c_atp_compositional_scaling/REPORT.md) | `304 B` | **防石头乘法运行态 ATP + 持续 Scaling Up `cap = 8 → 16 → 32 → 64`** | 同一冻结 `304 B` DNA 在 **36 概念顺序终身流** 单调跃升 **`8.4 → 12.8 → 23.7 → 25.9 / 36`**（每档 $p_{\text{Holm}} \le 1.59\times 10^{-5}$），自发停在 `37.0` 柱；ATP 显著节能（$p_{\text{Holm}}=1.02\times 10^{-8}$）；**诚实定位单一整体微柱池的 `0.63` 死记近邻上限**（`17/22` Holm，`384/384` 逐位一致） |
| **婴儿 4：`AV-2d` → `AV-2e`** | [`av2e_grand_unified_scaling`](../results/living_embodied/av2e_grand_unified_scaling/REPORT.md) | **`328 B`** | **双通路组合皮层（锐利髓鞘微柱 + Hill-2 协同熟悉度门控局部树突，零因子标签、100% 置换不变）× 防石头乘法 ATP** | **彻底打穿 `0.63` 死记硬背天花板**：4 个零样本未见组合跃升至 **`0.781`**（胜无 ATP 整体死记臂 `0.548`, **`+0.233`**, $p_{\text{Holm}}=2.37\times 10^{-8}$），仅用 `5.5` 根微柱（少 `2.8×`）且**总 ATP 砍半（`0.159` vs `0.306`, `−48.1%`）**；同时达 `90.6%` `>1` 静音、`99.94%` 凝视、**声带受伤自愈 `0.669 → 0.821`**、**双智能体对话 `85.9%`**（`448/448` 逐位一致） |
| **活体载体：`AV-3`** | [`av3_real_audio_visual_carrier`](../results/living_embodied/av3_real_audio_visual_carrier/REPORT.md) | `328 B` | **真实 `128×128` RGB 像素 + 真实 `16 kHz` 8 频段耳蜗/双共振峰 WAV + 零依赖 HTML5 摄像头/麦克风/音响浏览器载体** | 真实像素物体+字形 `'A'` 命名 **`WAV_cos = 0.971`**，`AUROC(>1) = 1.000`；**真实像素 `颜色×形状` 零样本未见组合 `UNSEEN_cos = 0.980`（3 选 1 `100.0%`）**；**双独立不同声道载体真 16 kHz WAV 对话 `100.0%`（cos `0.993`）**；**真 WAV 沙哑+混响自愈 `0.940 → 0.957`（`8/8` 全升）**；纯 CPU 全栈 **`p99 = 1.012 ms`**（大脑 `0.039 ms`，`19.8×` 实时余量） |
| **幼儿园/小学：`AV-4`** | [`av4_kindergarten_depth_sequence`](../results/living_embodied/av4_kindergarten_depth_sequence/REPORT.md) | **`336 B`** | **深度 `Depth=2`（`L1 → L2` 联合时序皮层 + `A1` 听觉时序迹）× 容量 `8 → 128` + 两步静默内心独白推理** | **无外部时钟双音节连续短句 `0.780`**（`cap=32` `0.797`，`Syl2=0.849`，胜单层 `+0.129`, $p_{\text{Holm}}=7.45\times 10^{-9}$）；**两步严格静默内心思考（看 `X` → `u≡0` 默念 `S1` → 说出 `S2`）首次跑通达 `0.645`**（胜无内心环 `+0.155`、胜单层 `+0.161`, $p_{\text{Holm}} \le 7.17\times 10^{-7}$）；64 复杂非线性字形 `19.4 → 27.7/64`（`14/16` Holm，`416/416` 逐位一致） |
| **自主学习与稀疏放大：`AV-5` → `AV-5b`** | [`av5b_phylogenetic_curiosity_scaling`](../results/living_embodied/av5b_phylogenetic_curiosity_scaling/REPORT.md) | **`316–328 B`** | **撤掉被动喂饭：基于原生 $\rho$ 三区仪表的自发好奇心发问 + 靶向静默自习 + `SparseCortex` 局部空间桶稀疏索引（`cap = 16 → 4,096`）** | 24 概念开放库（36 提问预算）**主动好奇心 `21.7/24`（`100%` 覆盖）显著碾压等额被动随机 `17.4/24`**（**`+4.28`**, $p_{\text{Holm}}=4.66\times 10^{-8}$），自主自习臂将 OOD 静音升至 `78.1%`（`+25%`）；128 概念开放库覆盖 `127.0/128`（`99.2%`）；**512 概念顺序单遍终身流在切入稀疏桶（`cap=256–4096`）后掌握数跃升至 `122.3`（`C`, `33×` 于稠密 `cap=64`）与 `174.6 / 512`（`A`），全满 `4,096` 微柱单拍仅 `0.0150 ms`（`1,333×` 实时余量）**（`10/12` Holm，`256/256` 逐位一致） |
| **System-2 复杂多步推理：`AV-6` → `AV-6b` → `AV-6d`** | [`av6d_pgpe_clipup_joint_system2`](../results/living_embodied/av6d_pgpe_clipup_joint_system2/REPORT.md) | **`388 B`** | **升级外层炼丹器（PGPE-ClipUp + 逐维自适应 $\sigma_i$ + `pop=192` + 乘法发育适应度）：零预加载底座、零冻结基因从 `0.0` 全基因共同演化 Wernicke 吸引子多跳内心独白 + 4 槽连续关系 WM + 反事实静默回溯** | `AV-6` 先在 `R2` 打出 `70.3% vs 26.6%`（$p_{\text{Holm}}=4.95\times 10^{-7}$），`AV-6b` 定位欠定裸 Adam 崩盘后，**`AV-6d` 全从 `0.0` 零冻结演化一次打穿全部三项 System-2 基元（`16/20` Holm 显著、`128/128` 逐位一致、`think_max_u ≡ 0.0`、`p99 = 0.0016 ms`、`>1` OOD 静默 `100%`）**：**`1/2/3-hop` 全获 `100.0%`**，自发递增思考步数 **`2.00 → 2.63 → 2.97`**（$p_{\text{Holm}}=3.28\times 10^{-7}$），**零样本未见 `4-hop` 外推达 `75.0%`（`0.796`）**（vs `A/B/C` `0.0%`，$p_{\text{Holm}}=1.19\times 10^{-6}$）；**`R2` 乱序未见实体 `A>B,B>C` 达 `89.8%`（`0.764`）**（vs `28.9%`，$p_{\text{Holm}}=3.63\times 10^{-8}$）；**`R3` 反事实静默回溯避坑达 `84.4%`**（vs `C` `18.8%`，$p_{\text{Holm}}=8.34\times 10^{-5}$） |

---

## 二、一键体验活体具身视听载体（眼 · 耳 · 口）

详见 [`results/living_embodied/av3_real_audio_visual_carrier/README_RUN.md`](../results/living_embodied/av3_real_audio_visual_carrier/README_RUN.md)：
```bash
cd results/living_embodied/av3_real_audio_visual_carrier
python3 carrier_web_server.py --host 127.0.0.1 --port 8765
# 浏览器打开 http://localhost:8765 即可通过摄像头、麦克风与音响与 328 B 婴儿大脑实时交互
```
同时在 [`results/living_embodied/av3_real_audio_visual_carrier/demo/`](../results/living_embodied/av3_real_audio_visual_carrier/demo/) 附带离线可试听的真实 `16 kHz` WAV 录音（含完整单生命交互、真实像素未见组合发声、双独立载体真实 WAV 对话与未知白十字零幻觉静音录音）。
