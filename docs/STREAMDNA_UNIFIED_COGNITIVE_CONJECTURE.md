# The `StreamDNA` Unified Cognitive Conjecture: Tokenizer-Free Continuous Streams, the Cognitive Coverage Meter $\rho$, and the Dual Engine of Self-Exploration and Imitation

> **Document Type**: Public Scientific Conjecture & Falsifiable Research Manifesto · 中文版：[`STREAMDNA_UNIFIED_COGNITIVE_CONJECTURE.zh-CN.md`](STREAMDNA_UNIFIED_COGNITIVE_CONJECTURE.zh-CN.md)  
> **Version**: 2026-12-22 · Building upon [`NORTH_STAR_V2_DIGITAL_GENOME.md`](NORTH_STAR_V2_DIGITAL_GENOME.md) and the Living Embodied empirical baseline (`Stage 1.0 → Stage 1.5, E1–S1.5-R6`)  
> **Evidentiary Boundary**: All embodied baselines summarized in Section 3 have passed independent native C++17 MuJoCo 4.2.0 FP64 recompilation and full-trajectory replay audits (`verify.py` + `sha256sum`). The cross-domain motor–acoustic–subvocal unification in Sections 1–2 and the roadmap in Section 4 are published here as **falsifiable scientific conjectures**, with no premature claims beyond audited data.

---

## 1. Motivation: Contemporary Foundation Models Invert Evolutionary Order

Contemporary mainstream AI (LLMs, VLMs, and VLAs) rests on an evolutionary inversion: **it treats written text and discrete tokenizers—a cultural byproduct of the last five thousand years—as the foundational substrate of intelligence**, uses offline global backpropagation to compress a massive static corpus into a frozen dense weight matrix, and strips out the learning and growth engine at deployment.

Three co-originating structural walls follow directly from this inversion:

1. **Hallucination (Absence of Geometric Known / Uncertain / Unknown Boundaries)**: Global backpropagation forces dense feature superposition without distinct overlapping fuzzy receptive-field prototypes $\{c_k, \beta_k\}$. Mastered causal laws, half-heard rumors, and complete blind spots traverse the exact same forward token-sampling pathway.
2. **Cognitive Stagnation (Offline-Locked Cognitive Ceiling)**: Training termination locks the cognitive horizon. Neither real-world anomalies nor "well-fed boredom" can autonomously expand that ceiling; growth halts until human engineers curate the next dataset.
3. **Catastrophic Forgetting and Classical Overfitting**: Static models memorize training particulars through parameter scale without endogenous early stopping; online gradient updates under distribution shift immediately overwrite prior competence.

Returning to biological first principles: **embodied intelligence does not require written text as an underlying representation.** Humans evolved complex spoken language, causal reasoning, cooperative hunting, toolmaking, and apprenticeship over millions of years; an illiterate craftsperson, navigator, or organizer exercises full real-world intelligence. Once the late crutch of discrete text is removed, motor control, spoken communication, inner thought, and spiral cognitive growth resolve into **isomorphic developmental processes of a single minimal digital genome (`StreamDNA`) operating over dimensionless continuous streams**.

---

## 2. Three Core Axioms

### Axiom 1: No Written Text · No Tokenizer · Dimensionless Continuous Stream Isomorphism

Inside a biological nervous system there are no `mm/s`, `rad`, `Hz`, or `150k-vocabulary Token IDs`—**all physical dimensions are relative**. After local receptor adaptation and an equalization bus (automatic DC removal and relative baseline scaling), every sensory input and motor output becomes mathematically isomorphic:

- **Somatic–Motor Stream**: Limb and trunk muscles act as dimensionless continuous output streams; proprioceptive, vestibular, and tactile signals act as dimensionless continuous input streams.
- **Acoustic Communication Stream (Speech as Motor Action, Hearing as Mechanoreception)**: The native carrier of communication is **sound**, not written text. Vocal cords, respiration, and articulators are ordinary continuous motor output channels, while the cochlea is an array of continuous mechanoreceptor input channels measuring air-pressure vibrations:
  - **Zero Tokenizer**: Dialects, foreign languages, prosody, neologisms, and rhythmic taps are all continuous dimensionless waveforms. What we call "words" and conceptual pauses emerge naturally as **cortical microcolumn attractors** along continuous streams that reliably evoke consistent physical or social causal consequences.
  - **Semantics and Truth as Physical/Social Causal Realization**: Emitting a sound wave is not next-token prediction; it is a causal intervention on the physical world and peers. Acoustic patterns that reliably evoke expected sensory consequences sharpen and consolidate, whereas ineffective or contradictory patterns remain in the uncertain zone.
- **Subvocalization (Abstract Thought) and Reading**:
  - When overt vocal muscles remain silent while internal vocal–auditory microcolumns continue oscillating in latent space, that silent internal acoustic stream *is* **inner speech (abstract thought and planning)**.
  - **Reading text is not a primitive modality**: Just as children first read aloud with a finger before internalizing into silent reading, reading written text is an acquired bridge projecting **visual stroke streams onto pre-existing internal acoustic microcolumns (subvocal streams)**.

```mermaid
flowchart LR
    M["Somatic Action <-> Tactile/Proprioceptive Stream (Physical Causal Base)"] --> A["Vocal Output <-> Auditory Vibration Stream (Tokenizer-Free Language & Social Causality)"]
    A --> I["Overt Silence / Internal Acoustic Oscillation (Subvocalization & Abstract Thought)"]
    V["Visual Light Stream (Observing Peer Actions + Viewing Written Glyphs)"] --> M
    V --> I
```

---

### Axiom 2: The Cognitive Coverage Meter $\rho$ and Three-Zone Geometric Boundaries

Across motor, acoustic, and higher-order knowledge spaces alike, any reproducible causal behavior over a fixed interaction window corresponds to a point or local submanifold in high-dimensional latent space, covered by on-demand recruited **overlapping fuzzy receptive-field microcolumns** $\{c_k, \beta_k\}_{k=1}^{M(t)}$ (prototype center $c_k$, confidence sharpness $\beta_k$).

We define the built-in **Cognitive Coverage Meter (Mastery Ratio)**:

$$\rho(t) = \frac{\operatorname{Vol}\big(\mathcal{M}_{\text{known}}(t)\big)}{\operatorname{Vol}\big(\mathcal{M}_{\text{ceiling}}(t)\big)} \in [0, 1]$$

- **Denominator $\operatorname{Vol}(\mathcal{M}_{\text{ceiling}})$ — Cognition of the World (Cognitive Horizon)**: The envelope of world states known to exist through self-probing, observing/hearing peer demonstrations, or internal dreaming.
- **Numerator $\operatorname{Vol}(\mathcal{M}_{\text{known}})$ — Cognition of the Self (Competence Envelope)**: The subspace where microcolumns have sharpened to high $\beta_k$ and reliably realize expected closed-loop outcomes on demand.

Three direct corollaries follow:

1. **Geometry of Cognitive Stagnation and Spiral Ascent**: An agent stops learning not because the numerator $\operatorname{Vol}(\mathcal{M}_{\text{known}})$ is infinite, but because **the denominator $\operatorname{Vol}(\mathcal{M}_{\text{ceiling}})$ is too small**, letting $\rho \to 1$ saturate prematurely (the illusion of "having learned everything"). Introducing new space into the denominator via physical anomalies, peer demonstrations, or internal dreaming drops $\rho$ and reignites exploration—producing **spiral cognitive ascent** (horizon break $\to$ $\rho$ drop $\to$ competence consolidation $\to$ standing on the new boundary to perceive the next unknown).
2. **Native Three-Zone Anti-Hallucination Map** (normalizing the current cognitive ceiling to $1$):

| Normalized Zone | Microcolumn Geometry | Cognitive State | Endogenous System Behavior |
| :--- | :--- | :--- | :--- |
| **$[0,\;\rho]$** | Inside a high-sharpness $\beta_k$ microcolumn core with stable closed-loop realization | **Clear Mastery** | High-confidence execution or response; overt exploration noise quiets down |
| **$[\rho,\;1]$** | Inside the perceived horizon, but $\beta_k$ remains broad with fluctuating realization residuals | **Heard-but-Uncertain** | **Native anti-hallucination zone**: uncertainty is flagged *prior* to generation, triggering targeted practice, inquiry, or verification toward $[0,\rho]$ |
| **$> 1$** | Novelty $d_{\min}(f, \{c_k\}) > \theta$, outside all existing microcolumns | **Never-Heard Unknown** | Honest admission of unknown; encountering new experience recruits a fresh microcolumn $c_{M+1}$ to expand the denominator without overwriting old columns |

3. **Structural Immunity to Classical Overfitting**: `StreamDNA` itself spans only a few hundred bytes, encoding local recruitment, sharpening, and settling laws rather than memorized dataset weights. Reaching $[0,\rho]$ triggers endogenous early stopping (refusing to overfit noise), while environmental shifts or bodily damage push states into $[\rho,1]$ or $>1$ for immediate local remodeling.

---

### Axiom 3: Minimalist Dual-Engine Closure — Only Self-Exploration and Imitation

Stripped of ad-hoc engineering modules, lifelong growth from a zero-synapse infant to higher intelligence requires **only two alternating engines**:

#### 1. Self-Exploration (Without External Dual: Overt Probing + Internalized Dream / Subvocalization)
- **Overt Probing (Expanding the Numerator)**: When $\rho < \rho^*$, underlying oscillators drive muscles and vocal channels to probe physical causality, consolidating $[\rho,1]$ into $[0,\rho]$.
- **Overt-Quiet / Internal-Active Dreaming (Expanding the Denominator, Preventing Denominator-Shrinking Cheating)**: When $\rho \ge \rho^*$, overt muscles quiet down to conserve energy, **but the underlying oscillators never extinguish**—they route into internal microcolumn latent space (**Dream Mode / subvocal research**). Internal oscillation probes frontier points $z_{\text{dream}}$ just beyond $\partial \mathcal{M}_{\text{known}}$, prying open $\mathcal{M}_{\text{ceiling}}$ from within so the system never stagnates in a shrunken comfort zone.

#### 2. Imitation (With External Dual: 1. Imitate to Expand the Denominator $\to$ 2. Raise $\rho$ to Emerge Judgment)
- **Infants Require No Innate Truth Judge**: Young children begin without independent truth-judgment capacity (when asked a binary verbal question, a toddler typically echoes the latter option out of recency). No adult truth classifier needs to be hard-coded at birth.
- **Step 1 — Imitate Peers to Open the Ceiling**: Seeing a peer perform an unmastered movement or hearing an unmastered acoustic stream $z_{\text{other}}(t)$ (**with zero underlying joint-torque or hidden-weight labels**) directly expands $\mathcal{M}_{\text{ceiling}}$, drops $\rho$, and provides an explicit sensory dual residual $e_t = z_{\text{other}}(t) - z_{\text{self}}(t)$—converting blind zero-order probing into directed closed-loop pursuit.
- **Step 2 — Raise $\rho$ in Closed Loop to Differentiate Judgment**: Imitation pulls novel patterns into $[\rho,1]$. Through repeated closed-loop physical and social interaction, only causally consistent patterns reliably realize expected outcomes and sharpen $\beta_k$ into $[0,\rho]$; blind recency echoing or contradictory patterns fail to stabilize $\rho$ and remain in $[\rho,1]$ or decay—**judgment emerges geometrically as a byproduct of raising $\rho$**.

---

## 3. Audited Empirical Foundations (Through `Stage 1.5`)

This conjecture is anchored in a sequence of pre-registered, independently recompiled and bit-replayed native C++17 MuJoCo 4.2.0 FP64 studies (`verify.py`) along the `basic-mind` Living Embodied track:

1. **`240 B` Zero-PPO Infant Genome Shatters the Frozen-Backbone Ceiling (`S1.5-B2-Exam`)**: Dropping frozen adult PPO policies and explicit matrix inversions entirely, a `240 B` purely evolved `Infant-StreamDNA` (born from all-zero synapses) achieved **`125/128 (97.66%)`** across four core injury arenas on 32 blind seeds (**`29/32` same-seed all-four-core pass** vs `1/32` for frozen-PPO champions `J18r1` and `E3`), solved `A→B→A` sequential faults without explicit 4-slot code (`26/32` vs `11/32`), and spontaneously evolved a 1D implicit mastery brake and loss-of-control wakeup.
2. **Biological Receptor Adaptation (AGC) and the Early-ATP Lockout Theorem (`S1.5-C → C3`)**: Proved that un-centered raw `-1g` gravity causes a `144×` squared-affinity hijack, whereas universal first-tick zero-mean/relative-scale receptor adaptation (AGC) rescues full-pool plasticity from `0/128 → 109/128`; analytically and empirically proved that unconditional synaptic maintenance taxes applied prior to basic locomotion lock evolution into a $\theta \cdot \text{decay} > 1$ zero-synapse stone equilibrium.
3. **Multiplicative Coverage $K = \rho V$ and Dual-Decrutched Greenhouse Emergence (`S1.5-R0 → R2`)**: Demonstrated that multiplicative known volume $K = \rho V_3$ breaks origin stone collapse; removing **both** runtime 24-ball atlas state machines and training-time storms/injuries yielded a calm-greenhouse `252 B FreeBrain` maintaining `100% (160/160)` blind uprightness under unseen `10×` storms and amputations, with a spontaneous `1.64×` proprioceptive injury wakeup and immediate post-repair quieting.
4. **CPG-Free Shared Microcolumn Self-Oscillation and Reward-Free Dimensionless Equalization Bus (`S1.5-R5 → R6`)**: A `272 B` shared `2×2` microcolumn recurrence kernel self-oscillated after removing dedicated `sin/cos` CPGs (`51/160` blind zero-shot waypoints); further removing external scalar speed rewards and privileged physical sensor units in favor of **internal self-estimation + an egalitarian dimensionless bus** (`284 B`, `S1.5-R6`) achieved the highest blind 5-arena waypoint pass count in that study (`67/160`; `58/96` vs `33/96` across quadruped injuries), establishing the first physical foothold for dimensionless continuous stream isomorphism.

---

## 4. Single-Track Falsifiable Experimental Roadmap

Subsequent work introduces no separate "discrete text / tokenizer branch"; every stage tests and attempts to falsify **one unified dimensionless `StreamDNA`** under sealed blind seeds and native physical replay:

| Stage | Experimental Target | Core Falsification Criteria (Sealed Blind Seeds & Native Replay) |
| :--- | :--- | :--- |
| **Step 1**<br>*Self-Exploration & Boundary Dream* | Integrate $\rho$-bifurcated internal/external oscillation and frontier `Dream Mode` (with physically unreachable wall cooldown) onto the dimensionless bus + growing microcolumn cortex | With zero external teacher, on-demand controllable behavioral volume $K = \rho V$ significantly exceeds both "stop-when-full" and "always-noisy" controls while cutting steady-state overt idle jitter energy by $\ge 70\%$ |
| **Step 2**<br>*Zero-Action-Label Cross-Morphology Imitation* | Student observes only teacher's macroscopic relative sensory trajectory $z_{\text{other}}(t)$ (zero joint-torque labels), including **amputated quadrupeds / hexapods watching intact quadruped teachers** | Unlocks high-difficulty modes where solo exploration scores $<5\%$ (e.g., sustained in-place spin, sharp stop-reverse), significantly beating time-shuffled sham demos and solo controls under cross-injury/cross-morphology blind exams |
| **Step 3**<br>*Tokenizer-Free Acoustic Stream Integration* | Keep core brain code unchanged; attach continuous **vocal output channels** and **auditory band input channels** to the dimensionless bus in a two-agent physical cooperation arena | Emerges "spontaneous vocal babbling $\to$ zero-label vocal imitation $\to$ continuous acoustic coordination to solve single-blind physical goals", while internal microcolumn geometry separates `$[0,\rho]$ instant action / $[\rho,1]$ uncertain verification / $>1$ novel sound recruitment` prior to execution |
| **Step 4**<br>*Internalized Subvocalization & High-DoF Bridging* | Test $\rho$-bifurcated vocal microcolumns entering overt-silent internal acoustic oscillation (subvocal planning), and extend to 3D dexterous manipulation and "visual glyph $\to$ internal acoustic stream" bridging | Internal subvocal rehearsal significantly improves delayed multi-step task success over vocal-oscillation-blocked controls; the identical dimensionless architecture binds visual glyphs to internal acoustic causality online with zero tokenizer |
