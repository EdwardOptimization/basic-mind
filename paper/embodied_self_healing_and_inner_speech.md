# Sub-Kilobyte Local Plasticity for Self-Healing 3D Bodies, Dexterous Hands, and Tokenizer-Free Inner Speech

**Companion Paper 2 (3D Embodied Control & Grounded Articulatory Cognition Wing) — `EdwardOptimization/basic-mind`**

> **Part of the 4-Repository Research Program:**
> - **Flagship Synthesis Paper**: [`scaling-local-optimizers-up`](https://github.com/EdwardOptimization/scaling-local-optimizers-up)
> - **Companion 1 (Streaming Language)**: [`bilevel-llm`](https://github.com/EdwardOptimization/bilevel-llm)
> - **Companion 2 (This Paper — 3D Self-Healing Bodies, Dexterous Hands & Tokenizer-Free Speech)**: [`basic-mind`](https://github.com/EdwardOptimization/basic-mind)
> - **Companion 3 (`Pure-2-Cell` Digital Phylogeny & Zero-Retrain Embodied Scaling)**: [`streamdna`](https://github.com/EdwardOptimization/streamdna)

---

## Abstract

We investigate how sub-kilobyte (`252–552 B`) immutable local-plasticity genomes—born with zero task synapses, zero backpropagation, zero Softmax, zero action/joint IDs (`0.0` 48-wire permutation error), and zero text tokenizers—acquire high-degree-of-freedom 3D sensorimotor control and continuous articulatory reasoning online during a lifetime. Across pre-registered, SHA-256-verified, bit-exact native C++17 FP64 studies in MuJoCo 4.2.0 (`>130,000` replayed trajectories) and continuous `16 kHz` Klatt articulatory acoustics, we establish four empirical results:
1. **Zero-Retrain 3D Cortical Scaling & Full-3-Axis `24-DoF` Dexterous Manipulation (`256 B`, `S2-S1..S2`, `S2-H1..H3b`)**: Pairing an always-on shared motor trunk beneath zero-initialized `LocalGate` residual microcolumns lifts 32-regime recall **`54×`** (`0.0029 → 0.1543`) and achieves extrapolative zero-retrain scaling across `M = 8 → 16 → 32 → 64` columns in 3D physics (`p_Holm ≤ 9.46e-4`, including unseen 12-DoF `Hex12`). Applied to 16–24 DoF multi-finger dexterous hands, a single frozen `256 B` genome achieves balanced 3-axis in-hand sphere rotation (`K = 0.2871`, `27.68%` strict pass; zero-shot unseen **`24-DoF Hand24 × 90 g` `K = 0.3107` / `30.58%`**; `NoPlastic = 0.000`).
2. **Unified `288–352 B` Cross-Morphology Chassis & Statistically Significant `30 s` Amputation Self-Healing (`S3-B1 → B4b`)**: Removing RBF prototypes, NLMS, CPG sinusoids, and pose primitives (`PRIMS`), one frozen `288–304 B` `L_phi`-mirrored genome simultaneously drives `6–12 DoF` legged bodies and `16–24 DoF` hands (`2.61×–2.91×` Holm-significant mirror gain on `Hand16` & unseen `Hand24 × 90 g`, `p_Holm = 0.00116`), breaks the **`30 s` real limb-severance online self-healing wall** (`F_sever ≡ 0 N·m`, paired `Plastic − NoHeal` DiD `p = 0.0197` on `Quad8` and **`p = 5.02e-5` on unseen `Hex12`**), and at `352 B` (`B4b`) achieves zero-template whole-body crouch (`52 mm`), command-triggered vertical leap (`p_Holm < 0.001`), `10°` steep-slope climbing (`+79%` to `+189%`), and **`0.47–1.36 mm/s` dead-stop braking**.
3. **Zero-Action-Label Cross-Morphology & `4×` Cross-Scale Imitation (`252–256 B`, `S2-I0..I2`)**: Observing only 3D macroscopic motion `[vx, vy, 0.2ωz]` on a dimensionless receptor-adapted bus (`Receptor AGC`), injured and unseen `12-DoF Hex12` bodies imitate `Quad8` teachers across `0.5× / 1.0× / 2.0×` body scales (`p_Holm ≤ 5.49e-6`).
4. **Tokenizer-Free `16 kHz` Articulatory Speech, Shared-Air Turn-Taking & Overt-Silent System-2 Self-Critique (`400–552 B`, `AV-1..8`, `Omni-1..11`)**: Coupling a 10-muscle continuous `16 kHz` Klatt vocal tract (randomized `10×10` orthogonal throat per life), 24-band Mel cochlea, and RGB retina into one switch-free 50 Hz cortex yields `100%` 6-syllable visual naming (`0.931–0.941` Mel cosine), `0.942–0.955` unseen `Consonant × Vowel` echo, `100%` branch-free OOD silence (`amp = 0.0000`), **emergent conversational turn-taking** driven by shared-air own-voice masking (`0.048 → 0.998`, `p_Holm = 5.59e-9`), **`66.7%–69.5%` unseen `3.5 s`-delayed multi-hop reasoning via overt-silent inner-voice self-critique (`u_throat ≡ 0.0`)** with zero-shot mid-life cortical column plug-in (`51.6%` vs `3.9%`, `p_Holm = 5.57e-6`), and `4.4×` zero-retrain scaling across `cap = 8 → 4,096` columns (`p99 = 0.0012 ms`).

---

## 1. Part I — 3D MuJoCo Zero-Retrain Scaling, Limb Self-Healing & Dexterous Manipulation

### 1.1 Resolving Flat-Column Cold-Start Collapse (`S2-S0 → S2-S2`)
In `S2-S0`, flat disjoint zero-born columns punished multi-column recruitment (`1`-col `0.217` vs `8`-col `0.046`) because each newly recruited column had to re-learn locomotion from scratch. Introducing an always-on shared motor trunk beneath zero-residual `LocalGate` microcolumns (`S2-S1`, `256 B`, 0 added genes) lifted pure-read recall `54×` and unlocked monotonic extrapolative zero-retrain scaling across **`M = 8 → 16 → 32 → 64`** on 36 conflicting 3D regimes (`S2-S2`, `32/32` seeds `D32 > D8` `p = 5.51e-7`, unseen `12-DoF Hex12` `p_Holm = 1.69e-6`).

### 1.2 Unified `6–24 DoF` `BodyDNA` (`S3-B1 → B4b`) & `24-DoF` Dexterous Hand (`S2-H2`)

| Study / Genome | Morphology & Task | Headline Native C++17 FP64 Blind Metrics (`n = 3` Evo Seeds, Holm-Corrected) | Honest Physical Boundary |
|---|---|---|---|
| **`S2-H2` (`256 B`)** | `16–20 DoF` train → **unseen `24-DoF Hand24 × 90 g`** | Balanced 3-axis `K = 0.2871` (`27.7%` pass); **unseen `Hand24 × 90 g`: `K = 0.3107` / `30.6%` pass** (`NoPlastic = 0.000`, `M = 0→16` `p_Holm = 4.65e-6`) | Non-spherical `RoundedCube` hits `0%` 90° static gravity-barrier face-flip (`S2-H3b`) |
| **`B1` (`288 B`)** | `Quad8 / Crawler6` → **unseen `12-DoF Hex12`**, **`30 s` real limb severance** | **`30 s` amputation DiD (`Plastic − NoHeal`)**: `Quad8` `+0.0121` (`p = 0.0197`), **unseen `Hex12` `+0.0224` (`p = 5.02e-5`)** across `>58B` `F_sever ≡ 0` checks | Pure leg evolution transfers weakly (`K ≈ 0.02`) to `Hand16/24` without co-evolution |
| **`B3b` (`304 B`)** | Unified single binary on **Legs (`6–12 DoF`) + Hands (`16–24 DoF`)** | Gentle `σ = 0.03` Hox unfreeze eliminates Gen-26 cliff; **`2.91×` (`Hand16`) & `2.61×` (unseen `Hand24 × 90 g`)** `L_phi` mirror gain (`p_Holm = 0.00116`, `3/3` seeds), `Hex12 U = 100%` | 4 s/axis short hand grounding concentrates Unified `B3b` hand gain along `±Z` |
| **`B4b` (`352 B`)** | Zero-`PRIMS` high-dynamic chassis (`Quad8 / Crawler6 / Hex12`) | Speed up to **`224–251 mm/s`**, 2 s tail braking **`0.47–1.36 mm/s`** (`134×–402×` drop), `52 mm` crouch, command leap **`p_Holm < 0.001`**, `10°` slope **`+79%..+189%`** | `Quad8/Hex12` `2.5×` heavy-load uprightness `44%–51%`; `1 s` braking transient |

---

## 2. Part II — Tokenizer-Free `16 kHz` Speech, Turn-Taking & System-2 Inner Speech (`AV-8 → Omni-11`)

| Milestone (`Bytes`) | Crutch Removed / Capability Tested | Native C++17 FP64 Blind Result (`32` Sealed Seeds, `u_throat ≡ 0` During Silent Thought) |
|---|---|---|
| **`AV-8` (`400 B`)** | Random `10×10` orthogonal 10-muscle `16 kHz` Klatt throat + 24-Mel cochlea | **`100.0%`** 6-syllable (`ma, pa, sa, shi, di, gu`) & onset ID from vision alone (`0.931` real-WAV cos), **`0.942–0.955`** zero-shot unseen `C×V` echo (`mi, ba, su, ta`), `0.0000` OOD silence |
| **`Omni-6 → Omni-7` (`472 B`)** | `0/10` state-machine/clock tokens in shared single-channel air (`ear = self + peer`) | Proves talk-over hits an acoustic self-cancellation wall (`Omni-6`); adding physical 600 ms echoic persistence + near-field masking spontaneously evolves **turn-taking (`0.048 → 0.998`, `p_Holm = 5.59e-9`)** |
| **`Omni-8 → Omni-9` (`536 B`)** | Closed-loop inner-voice self-critique + mid-life unseen object sprouting | Breaks `3.5–5.0 s` delayed reasoning wall (**`66.7%–69.5%`** unseen `3.5 s` silence vs `27.1%` open-loop, `p_Holm ≤ 5.57e-6`; `0.62` S1 vs `3.75` S2 silent hops) + **mid-life `+2.03` new columns plug zero-shot into silent thinking (`51.6%` vs `3.9%`)** |
| **`Omni-10 → Omni-11` (`536–552 B`)** | Modality-split `V1/A1` deleted → single undifferentiated sheet (`cap = 8 → 4,096`) | **`4.4×`** zero-retrain lifelong accuracy & **`6.0×–12.6×`** Wave-12 few-shot efficiency (`p99 = 0.0012 ms`); developmental bottleneck forces **`2.8×` column compression** & **`49.0%–52.1%` zero-shot unseen `(Color × Shape)` abstraction** |

---

## 3. Honest Architectural Boundary Motivating Companion Paper 3 (`streamdna v9`)
While `BodyDNA` (`256–352 B`) and `Omni` (`472–552 B`) eliminated tokenizers, Softmax, backprop, CPG sinusoids, pose templates, and mode switches, their C++ interpreters still retained domain-structured macro-wiring (~900 lines separating spinal/microcolumn/vocal pathways) and exposed a `-13.5 pp` cross-modal crosstalk tax when `V1/A1` were merged without sparse competition (`Omni-10`). Stripping away **100% of macro-anatomical interpreter scaffolding** down to two undifferentiated graph cells (`C_theta` + `L_phi`) under a single physical energy conservation law is the subject of Companion Paper 3 ([`streamdna`](https://github.com/EdwardOptimization/streamdna)).
