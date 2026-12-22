# Omni-8 Pre-Registration Lock (`LOCK.initial.md`)

- **Experiment**: `omni8_fastslow_thinking_brain`
- **Scientific Goal (Step-by-Step Upgrade from Omni-7 -> Sparse Long-Delay Conditional Thinking)**:
  Stand on Omni-7's verified 10-muscle Klatt vocal-auditory cortex (`D_ECHO = 30` physical 600ms echoic line, `0/10` banned state-machine tokens, emergent turn-taking, zero-switch OOD silence, `think_max_u == 0.0`) and add a **generic Slow Working-Memory & Executive Cortex (`SlowIsoSheet`, sharing the EXACT SAME `Gene::change` odd-symmetric StreamDNA local plasticity rule!)** to break the **sparse long-delay credit-assignment wall** on the pure Vision-Hearing-Speaking brain main track (ZERO limbs!).
- **Uncheatable Goal-Conditioned Thinking Protocol**:
  1. **Stage 1 (Fast 50 Hz Acoustic World)**:
     Identical to Omni-7 — 10s self-babbling on a per-life random 10x10 orthogonal vocal tract `Q`, shifted-2D visual naming (`6` objects -> `"ma","pa","sa","shi","di","gu"`), and self-voice spoken chain (`"shi"->"di"`, `"di"->"gu"`) via 600ms physical echoic persistence & emergent turn-taking.
  2. **Stage 2 (Sparse Long-Delay Social Reasoning School — Caregiver Smile `+1` / Head-Shake `-1` ONLY!)**:
     - Every life draws a **fresh secret rule `flip_rule in {0, 1}`** (50% chance baseline — outer DNA CANNOT memorize the rule!):
       mapping two spoken Context Cues (`Cue_0 = "ma"`, `Cue_1 = "pa"`) to **System-1 Direct Naming (0 silent hops: `Obj 3 -> "shi"`, `Obj 4 -> "di"`)** vs **System-2 Multi-Hop Reasoning (silent inner-speech chain: `Obj 3 -> "gu"`, `Obj 4 -> "gu"`)**.
     - Each social trial (20 online trials per life):
       1. Caregiver speaks Context Cue (`0.48 s` = 24 ticks) ->
       2. **TOTAL SILENCE DELAY (`2.0 s` = 100 ticks in Stage 2; UNSEEN `3.5 s` = 175 ticks in Stage 3 blind test!)** ->
       3. Shifted-2D visual object (`Obj 3` or `Obj 4`) appears -> Brain thinks silently (`0` or `>=1` inner-speech hops) and speaks 1 human syllable aloud ->
       4. **SINGLE TERMINAL TICK (~3.5s-5.0s after Context Cue!)**: Caregiver gives ONLY a **single scalar emotional reward `r_sparse in {+1.0 Smile, -1.0 Head-Shake}`** (ZERO spoken correction, ZERO 24-band spectral target!).
  3. **No Crutch #2 (Zero-Prior Slow->Fast Coupling)**:
     Slow Cortex outputs a generic continuous 2D executive/working-memory vector `wm_out[2]` coupled into `w_loop` with unconstrained zero-prior weights initialized at `mu = 0.0`!
- **3 Clean Experimental Arms**:
  - `A_FastOnly_NoSlowWM`: Fast Cortex + Inner-Speech Loop ONLY (no Slow WM/STC sheet -> forgets cue across 2-3.5s silence, stuck at ~50% chance!).
  - `B_FastSlow_NoInnerVoice`: Fast + Slow Dual Cortex, inner-speech loop ablated (remembers cue, cannot silently derive `"gu"` -> stuck at ~50% chance!).
  - `C_Omni8_FastSlow_Thinking`: **Fast Cortex + Slow Working-Memory/STC Cortex + Emergent Silent Inner-Speech Loop!**
- **Strict Audits**:
  - `0/10` banned state-machine/FIFO/clock tokens inside `OmniField8` + `0` `flip_rule` leakage inside brain.
  - Exact `odd100k == 0.0`, `zero100k == 0.0`, `perm48 < 1e-12`, `think_max_u == 0.0`, `p99(4096) < 0.25 ms`, `96/96` local C++17 FP64 bit-exact replay (`verify.py EXIT 0`).
