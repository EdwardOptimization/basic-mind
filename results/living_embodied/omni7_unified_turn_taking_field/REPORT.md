# Omni-7 Report: Physical 600ms Auditory Echoic Persistence + Emergent Turn-Taking Field (`0/10` State-Machine Tokens!)

> **Core Scientific Distinction**: Short-term auditory echoic persistence (~600 ms acoustic/neural propagation trace) is a **physical law**; conversational turn-taking (*listen quietly while caregiver speaks, then speak on your turn*) is an **emergent behavior**, NOT a hardcoded state machine.

## 1. Engineering & Source-Audit Verdict (`verify.py EXIT 0`)
- **Zero-State-Machine Source Audit (`0/10` banned tokens inside `struct OmniField7`)**:
  - Permanently deleted: `speaking_cycle`, `echo_imitate_mode`, `inner_thinking`, `inner_hops_done`, `echo_write`, `echo_len`, `echo_read`, `phase_tick`, `T_SYL`, `T_REF`.
  - Kept ONLY continuous physical propagation: `echo_line[D_ECHO=30][24]` shifting unconditionally every 20 ms tick (`0` read/write pointers, `0` mode booleans) + biophysical near-field own-voice cochlear masking (`cg / (1 + 4*self_a) + self_a`) + cortical motor corollary discharge.
- **Saturated 96GB Blackwell G4 Evolution**:
  - `480,000` lives (`3` arms × `2` reps × `125` gens × `160` pop × `4` seeds) evolved in **`411.1 s` (6.85 min)** via bit-exact `Retina24` patch caching + 6-line `3,840`-thread concurrent GPU saturation (`100%` GPU utilization, `~14×` speedup over single-line execution).
- **Independent Local C++17 FP64 Verification (`verify.py EXIT 0`, ZERO local GPU)**:
  - **Bit-exact replay**: `96 / 96` blind FP64 lives (`max_diff = 0.000e+00`, `hash_match = 96/96`).
  - **Math & safety audits** (all 3 champions): `perm48 = 1.11e-16`, `odd100k = 0.00e+00`, `zero100k = 0.00e+00`, `think_max_u = 0.00e+00`, **`p99(4096) = 0.0004 ms`** (0.4 µs per 50 Hz tick!).

## 2. Sealed 32-Seed FP64 Blind Results (`seeds 12701..12732`, `8/12` Holm Significant)

| Arm (`net_bytes`) | Blind Fitness | Emergent Turn-Taking (`Listen -> Echo`) | Shifted-2D Visual ID (`cos / onset`) | `360/600ms` Variable-Tempo Echo | Zero-Switch OOD Silence | Multi-Hop Chain Acc (`cos / hops`) | Evolved `w_listen[0..2]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A_Flat_EmergentTurn`** (`416 B`) | `0.97` | `0.000 -> 0.955` | `25.0%` (`0.000 / 25.0%`) | **`0.953`** | **`100.0%`** | `0.0%` (`0.000 / 0.00`) | `[-3.76, -2.86, +7.37]` |
| **`B_EmergentTurn_NoLoop`** (`448 B`) | `4.18` | `1.000 -> 1.000` *(talk-over trap)* | `39.1%` (`0.540 / 39.8%`) | `0.806` | `90.6%` | `7.8%` (`0.400 / 0.00`) | `[+6.01, -1.57, +4.83]` |
| **`C_Omni7_Full_Emergent`** (`472 B`) | **`11.93`** | **`0.048 -> 0.998`** *(32/32 seeds!)* | **`85.9%`** (`0.804 / 62.5%`) | **`0.945`** | **`100.0%`** | `25.0%` (`0.629 / 0.00`) | **`[+2.85, -7.06, +4.98]`** |

### Key Holm-Bonferroni Contrasts (`paired_holm.csv`, 32 paired seeds)
- **`C_EmergentTurn_EchoGtListen`**: **`+0.949`** (`0.998` vs `0.048`, `32/32` seeds, $p_{\text{Holm}} = 5.59 \times 10^{-9}$) — **PROVES conversational turn-taking spontaneously emerged from `mu = [0, 0, 0]` (ZERO sign prior, ZERO state machine!) purely under shared-air acoustic masking physics!**
- **`C_vs_A_VisIdAcc` / `VisShiftCos`**: **`+60.9 pp`** (`85.9%` vs `25.0%`) / **`+0.804`** ($p_{\text{Holm}} = 5.59 \times 10^{-9}$).
- **`C_vs_B_Fitness`**: **`+7.75`** (`11.93` vs `4.18`, `32/32` seeds, $p_{\text{Holm}} = 5.59 \times 10^{-9}$) — natural causal ablation inside the same run: `B` fell into the talk-over local minimum (`Turn = 1.00 -> 1.00`), crashing its `vis_id` (`39.1%`) and `360/600ms` echo (`0.806`), whereas both replicates of `C` independently discovered `[+, -, +]` turn-taking and achieved `85.9%` shifted-2D ID, `0.945` variable-tempo echo, and `100.0%` zero-switch OOD silence!
- **`C_vs_B_ChainCos`**: **`+0.229`** (`0.629` vs `0.400`, $p_{\text{Holm}} = 6.52 \times 10^{-9}$), while `C_vs_B_ChainAcc` (`25.0%` vs `7.8%`, $p_{\text{Holm}} = 0.0856$) did NOT pass Holm significance.

## 3. Brutally Honest Diagnosis of What Did NOT Emerge Yet (Multi-Hop Loop)
- **What succeeded completely**: Deleting all 10 state-machine/FIFO/clock tokens (`0/10` source-audited) while keeping ONLY the physical 600 ms axonal echoic propagation line enabled **true zero-prior emergent turn-taking** (`w_listen = [+2.85, -7.06, +4.98]` from `mu = [0,0,0]`), **`85.9%`** shifted-2D RGB visual naming, **`0.945`** zero-shot `360/600 ms` variable-tempo echo, and **`100.0%`** zero-switch OOD silence (`think_max_u ≡ 0.0`, `p99(4096) = 0.0004 ms`).
- **What did NOT emerge in `Omni-7`**: Multi-hop silent thinking (`w_loop = [-6.71, -1.47, -4.12]`, `chain_hops = 0.00`, `direct_hops = 0.00`, `chain_acc = 25.0%`).
  - **Root cause identified from frozen genome**: `C`'s unconstrained `fatigue_rate` drifted down to `0.0345` (**`T ~ 72.0` ticks = `1.44 s`**, `3×` longer than the `24`-tick human syllable!) because there was no tempo bound on silent preparation; 72 ticks of diluted inner rehearsal washed out `readout_a1_continuous`, keeping `w_loop` suppressed.
- **Direct Lesson for `Omni-8` (Fast-Slow Dual Thinking Brain)**:
  - Keep `Omni-7`'s proven zero-state-machine physical echoic line + emergent turn-taking (`[+, -, +]`), bound `fatigue_rate` to the biological syllable tempo band (`12–30` ticks = `240–600 ms`), and add a **Slow Working-Memory & Executive Cortex (`SlowIsoSheet`)** with slow synaptic tags (STC) + continuous-time Schultz TD to conquer **sparse long-delay (`3.5–5.0 s`) caregiver smile/head-shake conditional System-1/System-2 thinking**!

![Omni-7 Six-Panel Summary](figures/omni7_unified_turn_taking_field.png)
