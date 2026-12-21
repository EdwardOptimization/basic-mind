# AV-3 活体具身视听载体（眼 · 耳 · 口）端到端真实信号验收报告

> **核心结论**：将 `AV-2e` 演化出的 **`328 B` 大一统双通路 `AV-StreamDNA`**（`D_ATP_Dual`，零分词器、零文本、零冻结权重、零 Softmax、零反向传播、零本机 GPU）封装进原生 C++17 FP64 引擎，直接接入真实 `128×128×3` RGB 像素相机流与真实 `16 kHz` 8 频段耳蜗 / 双共振峰 PCM 音频流，`AV-3/verify.py` 全部验收通过（退出码 **`0`**）。

## 一、端到端真实信号实测总表（零本机 GPU，纯 CPU 50 Hz 实时闭环）

| 实测考场（真实 128×128 RGB 像素 + 真实 16 kHz WAV） | 实测成绩 | 备注 |
|---|---:|---|
| 4 类真实图形 + 字形 `'A'` 语音命名保真度（8 轮均值） | **`WAV_cos = 0.971`** | 4 选 1 辨识率 `78.1%`（T3 达 `100%`），主动中央凹眼动误差 `0.112` |
| **真实像素 `颜色×形状` 零样本组合命名**（3 个从未见过的像素组合） | **`UNSEEN_cos = 0.980`** | **3 选 1 零样本准确率 `100.0%` (`12/12`)**；已见组合 `0.988` |
| **双独立载体真实 16 kHz WAV 语音对话**（两台不同随机声道） | **`Acc = 100.0%` (`16/16`)** | 真实 PCM 音频互通余弦 **`0.993`** |
| **真实 WAV 声带沙哑 + 房间混响零标签在线自愈** | **`0.940 → 0.957`** | `8/8` 轮全部正向恢复（最优 `0.915 → 0.968`） |
| 未知物体 `>1` 三区防幻觉区分度（`AUROC`） | **`AUROC(>1) = 1.000`** | `8/8` 轮完美分离（`Σp_k`: `0.365` vs `0.040`，`9.2×` 落差）；白十字严格静音，紫色字形 `'B'` 因色相与已见物体部分重合令静音率为 `50%`（诚实记录） |
| 严格静默潜意识梦境回放（`Subvocal Dream`） | **`max |u| = 0.0`** | 零外显声音泄露 |
| **50 Hz 全栈 CPU 实时延迟（视觉 + 耳蜗 + C++17 大脑）** | **`p99 = 1.012 ms`** | 纯大脑 **`0.0393 ms`（39 微秒）**，比 20 ms 实时预算快 **`19.8×`** |

## 二、可试听真实 16 kHz WAV 演示与一键启动

- 启动指南：[README_RUN.md](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av3_real_audio_visual_carrier/README_RUN.md) · 浏览器载体：[carrier_web_server.py](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av3_real_audio_visual_carrier/carrier_web_server.py)
- 演示录音目录：[demo/](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av3_real_audio_visual_carrier/demo/)（含 `demo_full_life_interaction.wav`、`demo_two_carrier_dialogue.wav`、`unseen_combo_*.wav`、`infant_unseen_white_cross_silent.wav`）
- 高清六面板图：[av3_live_carrier_verification.png](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av3_real_audio_visual_carrier/figures/av3_live_carrier_verification.png)
- 汇总与独立验证：[carrier_summary.json](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av3_real_audio_visual_carrier/results/carrier_summary.json) · [verify.py](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av3_real_audio_visual_carrier/verify.py) · [checksums.sha256](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av3_real_audio_visual_carrier/checksums.sha256)
