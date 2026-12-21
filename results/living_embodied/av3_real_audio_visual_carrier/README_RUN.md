# AV-StreamDNA 活体具身视听载体（眼 · 耳 · 口）一键启动指南

本载体将仅 **`328 B`** 的大一统双通路 `AV-StreamDNA`（零分词器、零文本、零冻结权重、零 Softmax、零反向传播、零本机 GPU）封装进原生 **C++17 FP64 50 Hz 实时闭环引擎**（单拍大脑延迟 `< 0.08 ms`，全栈视觉+耳蜗+大脑 `< 2 ms`），直接对接电脑或手机的 **摄像头 + 麦克风 + 音响**。

## 一、如何立刻与“婴儿”面对面互动

在本机终端执行：

```bash
cd /home/quyaonan/workspace/basic_mind/results/living_embodied/av3_real_audio_visual_carrier
CUDA_VISIBLE_DEVICES="" python3 carrier_web_server.py --host 127.0.0.1 --port 8765
```

若通过 SSH 远程连接，只需将端口 `8765` 转发到本地电脑（`ssh -L 8765:127.0.0.1:8765 <user>@<host>`），然后在 Chrome / Edge / Safari 中打开：

> **http://localhost:8765**

## 二、界面操作说明

1. **▶ 启动摄像头与麦克风**：授权浏览器摄像头与麦克风权限。画面中的绿色方框就是它**无物理电机、自主移动的 2D 软件中央凹眼动**（自动追随移动或高对比度物体）。
2. **出生即 0 微柱（零突触白板）**：刚启动时处于未知区 `> 1`（红色徽章），会自动进行轻声牙牙学语探索并保持对未见物体的诚实静音。
3. **🎤 按住教说话（模仿）**：把一个物体（如红杯子、手势、纸上画的字母）举到镜头前，按住此按钮并对着麦克风清晰发出连续音节（如“ma-ma”“bi-bi”），松开后听它自己模仿发声。
4. **😊 按住微笑正反馈（无需音频示范）**：当它偶尔发出的声音接近你想要的声音时，按住微笑按钮给予看护人正反馈，200 ms 延迟社会资格迹会在线强化该发声模式。
5. **🌙 静默默念回放（Subvocal Dream）**：触发严格静默（`u_vocal ≡ 0`）的海马回放巩固，不发出任何外显声音即可提升刚接触概念的发音准确度。
6. **🔒 纯读考场模式**：关闭一切在线可塑性与探索噪声，直观检验三区认知仪表盘（`[0, ρ]` 清楚掌握 / `[ρ, 1]` 不确定 / `> 1` 未知诚实静音）、生长微柱数（上限 64）与实时 ATP 代谢条。
7. **🔄 零突触重生**：一键将全部突触与微柱清零回到 0 柱婴儿出生态。

## 三、离线可试听真实 16 kHz WAV 演示录音

位于 [demo/](file:///home/quyaonan/workspace/basic_mind/results/living_embodied/av3_real_audio_visual_carrier/demo/)：
- `demo_full_life_interaction.wav`：单生命完整交互（牙牙学语 → 教学 → 独立命名 → 见未知物体诚实静音）
- `demo_two_carrier_dialogue.wav`：两台不同随机声道的独立载体用纯 16 kHz 连续语音对话
- `unseen_combo_*.wav`：零样本看懂从未见过的真实像素 `颜色×形状` 组合后直接发出的 16 kHz 连续语音
- `infant_unseen_white_cross_silent.wav`：看到从未教过的真实像素白十字时的零幻觉静音录音
