# Omni-9 Report: Closed-Loop Inner-Voice Self-Critique + Live Mid-Life Cortical Growth (`13/14` Holm, `0/13` Banned Tokens!)

> **Milestone Achievement**: On the pure Vision–Hearing–Speaking brain track (ZERO limbs, ZERO macro state machines, `0/13` banned tokens), upgrading `SlowIsoSheet` from `Omni-8`'s open-loop bias into a **Closed-Loop Inner-Voice Critic (`W_crit`, sharing the exact same odd-symmetric `Gene::change` StreamDNA plasticity rule)** shatters the **`33.3%` open-loop theoretical wall** on a 3-node associative ring (`"pa" -> "shi" -> "di" -> "pa"`), achieving **`67.2%` @ `2.0 s` silence** and **`66.7%` @ 100% HELD-OUT UNSEEN `3.5 s` silence (`~5.0 s` span)** across 32 blind FP64 seeds — AND dynamically grows **`+2.03` new cortical columns in mid-life** for a brand-new unseen object **`Obj 6` (`"mi" -> "pa"`)** that plugs **ZERO-SHOT into the silent thinking loop (`51.6%` vs `3.9%` for `Omni-8`, NEVER rewarded in Social School and NEVER in evolution fitness!)** with **`90.6%` zero-forgetting childhood retention**!

## 1. Engineering, Audit & Anti-Goodhart Verification (`verify.py EXIT 0`)
- **Zero-State-Machine & Zero-Leak Source Audit (`0/13` banned tokens inside `SlowIsoSheet + OmniField9`)**:
  - Permanently `0` occurrences of: `speaking_cycle`, `echo_imitate_mode`, `inner_thinking`, `inner_hops_done`, `echo_write`, `echo_len`, `echo_read`, `phase_tick`, `T_SYL`, `T_REF`, `flip_rule`, `tgt_0`, `tgt_1`.
  - **100% Held-Out Zero-Shot Metrics**: Neither `ring_acc_35s` (unseen `3.5 s` silence delay) nor `new_obj_think_acc` (zero-shot silent thinking through mid-life grown `Obj 6`) enters `out.fitness` at all!
- **Anti-Goodhart Iteration Log (Honest Record)**:
  - v1 (`g65`) exposed a classic shortcut: ignoring vision (`vis = 6%–19%`, `o6d = 0%`, `0.0` hops) and shouting one fixed syllable hit `100%` on whichever cue matched that syllable (`50%` average across 2 cues). Adding per-cue harmonic mean **`cue_f1 = F1(acc_cue0_2s, acc_cue1_2s)`** and restricting `H3(hop0, hop1, hop2)` strictly to `2.0 s` trials killed the shortcut to **`0.00`**, unlocking **3/3 independent replicates** of `C`!
- **Saturated 96GB Blackwell Evolution**:
  - `748,800` lives (`3` arms × `3` reps × `130` gens × `160` pop × `4` seeds) evolved in **`1,086.3 s` (18.1 min)** at `100%` GPU utilization (`5,760` concurrent threads across all 9 lines).
- **Independent Local C++17 FP64 Verification (`verify.py EXIT 0`, ZERO local GPU)**:
  - **Bit-exact replay**: `96 / 96` blind FP64 lives (`hash_match = 96/96`, `max_diff = 5.00e-09` CSV rounding).
  - **Math & safety audits** (all 3 champions): **`perm48 = 0.00e+00`**, **`odd100k = 0.00e+00`**, **`zero100k = 0.00e+00`**, **`think_max_u = 0.00e+00`**, **`p99(4096) = 0.0023 ms`**.

## 2. Sealed 32-Seed FP64 Blind Results (`seeds 14901..14932`, **`13/14` Holm Significant!**)

| Arm (`net_bytes`) | Blind Fitness | 3-Node Ring `2.0s` (`ceil=33%`) | **HELD-OUT `3.5s` (`~5.0s`)** | Exact Hop Acc (`0 / 1 / 2` hops) | Silent Hops (`d=0 / 1 / 2`) | Mid-Life `Obj 6` (`+Cols / Dir / 0-Shot Think`) | Old Retain / Echo / Obj 7 OOD Sil |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A_OpenLoop_Omni8`** (`528 B`) | `7.12` | `26.6%` | `27.1%` | `75.0 / 0.0 / 5.5%` | `0.00 / 0.00 / 0.00` | `+2.16 / 78.1% / 3.9%` | `85.9% / 0.933 / 96.9%` |
| **`B_ClosedLoop_NoInnerVoice`** (`524 B`) | `7.32` | `31.8%` | `30.7%` | `88.3 / 0.0 / 5.5%` | `0.00 / 0.00 / 0.00` | `+2.53 / 93.8% / 0.8%` | `80.5% / 0.926 / 81.3%` |
| **`C_Omni9_InnerCritic_Growth`** (`536 B`) | **`10.26`** | **`67.2%`** | **`66.7%`** | **`82.8 / 68.0 / 50.0%`** | **`0.76 / 1.81 / 1.66`** | **`+2.03 / 71.9% / 51.6%`** | **`90.6% / 0.934 / 93.8%`** |

### Key Holm-Bonferroni Paired Contrasts (`paired_holm.csv`, 32 Blind Seeds, `13/14` Passed)
- **Breaking the `33.3%` Open-Loop Wall (`2.0 s` & Held-Out `3.5 s`)**:
  - `C` **`67.2%`** @ 2.0s (`+40.6 pp` vs `A`, `+35.4 pp` vs `B`, `+33.9 pp` vs chance; all $p_{\text{Holm}} = 5.57 \times 10^{-6}$, `29–31/32` wins).
  - **100% Held-Out Unseen `3.5 s` Delay (`~5.0 s` span!)**: `C` **`66.7%`** (`-0.5 pp` zero-drop extrapolation! `+39.6 pp` vs `A`, `+35.9 pp` vs `B`, `+33.3 pp` vs chance; $p_{\text{Holm}} \le 5.57 \times 10^{-6}$, `30–31/32` wins).
- **Live Mid-Life Cortical Growth -> Zero-Shot Thinking Loop Plug-In (`Obj 6 = "mi"`)**:
  - Grew **`+2.03` new L3 columns** on `32/32` seeds ($p_{\text{Holm}} = 2.80 \times 10^{-6}$) while preserving **`90.6%`** childhood visual naming (zero catastrophic forgetting) and **`93.8%`** selective OOD silence on untaught `Obj 7`.
  - **100% Held-Out Zero-Shot Silent Thinking through brand-new `Obj 6`**: **`51.6%`** (`1.41` silent hops, `think_max_u ≡ 0.0`, **`+47.7 pp` vs `A` `3.9%`**, $p_{\text{Holm}} = 5.57 \times 10^{-6}$; beats `33.3%` chance $p_{\text{Holm}} = 9.90 \times 10^{-4}$, `28/32` wins!).
- **Within-Life Sparse Smile/Head-Shake Learning**: **`34.4% -> 55.5%`** (`+21.1 pp`, $p_{\text{Holm}} = 4.71 \times 10^{-4}$).
- **Zero-Prior Emergent Inner-Critic Law (`C`, from `mu = 0.0`)**: `tau_wm = 5.42 s`, `slow_mod_w = +3.28`, **`w_loop_ctx = +8.62`** (raises verification bar when holding task context!), **`w_loop_eval = -8.36`** (accepts smiling inner thoughts and rejects non-matching thoughts silently!).
- **Universal Emergent Turn-Taking (`3/3` Arms)**: ALL THREE arms again independently evolved exact `[+, -, +]` from `[0, 0, 0]` (`C: w_listen = [+2.58, -7.31, +5.54]`, `0.034 -> 0.999`, `32/32` seeds, $p_{\text{Holm}} = 3.26 \times 10^{-9}$).

## 3. Honest Limitations & Next Step (`Omni-10`)
1. **1/14 Non-Significant Contrast (`C_ExactHop_D2GtD1`, `p_holm = 0.933`)**: `C` strongly separated `d=0` vs `d=1` (`0.76 vs 1.81` hops, `31/32` seeds, $p_{\text{Holm}} = 5.57 \times 10^{-6}$, `acc_hop0 = 82.8%`, `acc_hop1 = 68.0%`), but on `d=1` trials occasional full-cycle overshoots (`1 + 3 = 4` hops) raised mean `hops_d1` (`1.81`) slightly above `hops_d2` (`1.66`, `acc_hop2 = 50.0%`).
2. **Modality-Split L1 & Scaling Law (`Omni-10`, ALREADY RUNNING ON AUTODL!)**: `Omni-9` still kept hand-split `sheet_v1 / sheet_a1`; **`Omni-10`** merges them into ONE single unified multimodal L1 sheet (`0/15` banned tokens) and tests the **zero-retrain cortical growth scaling law (`cap = 8 -> 16 -> 32 -> 64 -> 256 -> 4096`)** across 72 lifelong concepts!

![Omni-9 Six-Panel Summary](figures/omni9_inner_critic_growth.png)
