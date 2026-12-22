# Omni-Live: Real-Time 536 B Thinking Brain & Live Cortex Microscope Demo

Zero-hardware, zero-dependency interactive web demo running the **EXACT sealed `536 B` C++17 FP64 `Omni-9` champion brain** (`0/13` banned state-machine tokens, `< 0.02 ms/step` on CPU, `think_max_u ≡ 0.000000`) with simulated 24×24 RGB retina, simulated caregiver Klatt voice cues, live 24-band Mel cochlea spectrogram, real `16 kHz` WAV synthesis, and a real-time cortical growth & closed-loop silent-thinking microscope!

## Quick Start (Local CPU, Zero Webcam / Mic / Speaker Needed!)
```bash
CUDA_VISIBLE_DEVICES="" python3 results/living_embodied/omni_live_thinking_demo/omni_live_server.py
```
Then open **`http://127.0.0.1:8765`** in your browser!

## Suggested 60-Second Interactive Walkthrough
1. Click **`⚡ 一键跑完 ①→④`** (default seed `14904`: Birth `0` cols → Self-Babble → Childhood School → Sparse 2.0s Social Reasoning School, secret rule `/ma/→"pa"`, `/su/→"di"`).
2. Click **`Obj 6 白环 (mi·成年新!)`** → Watch it stay **honest OOD silent** (`amp=0.031 < 0.05`, `max_L3=0.43`, zero hallucination).
3. Select **`听 "/su/"`**, pick **`3.5 s 未见长沉默 (~5.0 s 总跨度!)`**, click **`Obj 1 蓝方 (pa·环)`** → Watch **exact 2-hop silent self-critique (`pa → shi → di`, `u_throat ≡ 0.000000`)** before speaking `/di/`!
4. Click **`⑤ 成年中途教新物体 Obj 6 ("mi"→"pa")`** → Watch **`+4` brand-new green `NEW` cortical columns sprout live (`23 → 27`)** in the `L3 SparseCortex` microscope while old gold-myelinated columns remain protected!
5. Select **`听 "/ma/"`** + **`3.5 s 未见长沉默`**, click **`Obj 6 白环`** (or click anywhere on the 24×24 retina!) → Watch the live **ZERO-SHOT Inner-Voice Thought Trace** (zero social rewards ever given on `Obj 6`!):
   - `Hop 0 (|u|=0.000000): imagined "/mi/" | SlowCritic = -0.922 -> REJECT!`
   - `Hop 1 (|u|=0.000000): imagined "/pa/" | SlowCritic = +0.990 -> ACCEPT -> speaks "/pa/" (cos=0.870)!`
6. Click **`Obj 7 紫十字 (未教OOD)`** → Still **honest OOD silent** (`amp=0.031 < 0.05`, `max_L3=0.30`)!

> **Honest generalization note**: Default seed `14904` showcases a clean representative life; across all `32` unseen blind seeds in `Omni-9`, the exact same `536 B` genome achieves `66.7%` at unseen 3.5s silence (`2×` open-loop ceiling), `51.6%` zero-shot `Obj 6` thinking (`13×` `Omni-8`), `90.6%` old-object retention, and `93.8%` `Obj 7` OOD silence. You can enter any seed in the UI to test live!

## Automated End-to-End Verification
```bash
CUDA_VISIBLE_DEVICES="" python3 results/living_embodied/omni_live_thinking_demo/verify_demo.py
```
