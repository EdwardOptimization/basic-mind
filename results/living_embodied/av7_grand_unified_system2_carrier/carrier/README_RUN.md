# AV-7 大一统 System-2 活体具身视听载体（400 B · 4,096 稀疏微柱 · 真实 128×128 RGB 像素 + 16 kHz WAV）

本目录将 **`AV-7`（`400 B` 零冻结从零共同演化的 `D_GrandUnified_AV7`）** 直接封装为原生 **C++17 FP64 `cap = 4,096` 稀疏皮层实时引擎**，零文本、零分词器、零 Softmax、零反向传播、零本机 GPU，在普通 CPU 上即可端到端跑通真实像素与真实 `16 kHz` 连续声波下的：
1. 真实像素物体命名与 `>1` 未知物体诚实静音；
2. 真实 `16 kHz` WAV 严格外显静默（`u ≡ 0`）多跳内心独白推理；
3. 真实 `16 kHz` WAV 4 槽连续前额叶乱序关系推理（`A>B, B>C`）；
4. 真实 `16 kHz` WAV 反事实静默痛觉回溯避坑；
5. 全栈实时延迟实测与可试听 `.wav` 录音导出。

## 一键运行真实像素 + 真实 16 kHz WAV 活体端到端基准

```bash
cd /home/quyaonan/workspace/basic_mind/results/living_embodied/av7_grand_unified_system2_carrier/carrier
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" python3 run_av7_carrier_bench.py
```

输出：
- `carrier_benchmark.json`：全栈指标与实时延迟报告
- `demo/av7_real_pixel_naming.wav`：真实像素物体命名 16 kHz 语音
- `demo/av7_ood_honest_silence.wav`：未知白十字诚实静音录音
- `demo/av7_real_wav_3hop_reasoning.wav`：真实 16 kHz 多跳静默内心独白后发出的答案语音
- `demo/av7_real_wav_backtrack_safe.wav`：反事实静默回溯避开陷阱后发出的安全语音
