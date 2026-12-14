# `basic-mind`

> **Toward Native Lifelong-Adaptive Embodied Brains & Evolved Digital Genomes**: An empirically audited research & engineering monorepo progressing from **external directional boundary shields** (`Gen 1`) to **sub-millisecond three-factor synaptic plasticity & zero-cache REM sleep** (`Gen 2`), **pose-free branch-free neuromodulation, zero-shock sleep morphogenesis, mid-life organ grafting, and counterfactual rehearsal** (`Gen 3`) in **MuJoCo 4.0**, alongside **`Meta-Genome v1–v6`** (`200–512 byte` Darwinian-evolved local plasticity, single-zygote multicellular mitosis, chemical synaptogenesis, and GRN memory-persistence/retrieval diagnostic suites evaluated zero-shot across aliased causal topologies and 6-player PVP arenas without online backprop).

CI workflow: [.github/workflows/ci.yml](.github/workflows/ci.yml) · North Star 2.0 Charter: [docs/NORTH_STAR_V2_DIGITAL_GENOME.md](docs/NORTH_STAR_V2_DIGITAL_GENOME.md) · Roadmap: [docs/LIFELONG_PLASTICITY_DIRECTION.md](docs/LIFELONG_PLASTICITY_DIRECTION.md) · License: [MIT](LICENSE)

---

## Motivation: Why Frozen Foundation Policies Are Not Enough for Physical Contact

Modern vision-language-action (VLA) and imitation policies ship with **frozen weights** at deployment:
1. **First-contact fragility**: When encountering a thin crystal glass disguised as a heavy mug, an eccentric liquid load, a jammed child-lock drawer, or a micro-offset chamfered socket, frozen policies apply nominal force blindly—while online gradient backpropagation (`Adam` / online RL) introduces severe oscillation and latency (`93.8%` fragile crush rate in our benchmarks).
2. **Goldfish amnesia & privacy limits**: Even when reactive force control fumbles open a hidden latch after 70 steps, a stateless policy forgets everything on the next reset unless raw user-home camera streams are cached and uploaded for cloud fine-tuning.
3. **Static capacity & body lock-in**: Initializing a giant dense network on Day 0 wastes active compute and overfits spurious cues, while a tiny fixed dense core saturates under conflicting physical regimes and breaks if sensors or actuators are upgraded mid-life.

`basic-mind` investigates how an embodied nervous system can **survive unfamiliar physics in `< 1 ms` without online backprop**, **internalize 1–3 experiences overnight with `buf == 0` zero sample caching**, **rehearse failed attempts via multi-step world models + empty-hand shadow practice**, and **grow/graft new neural circuits during sleep without waking control shock**.

---

## Trilogy Overview & Empirical Progression

Every generation in this monorepo is **100% self-contained**, paired with sealed `weights_only=True` checkpoints, SHA-256 provenance manifests, one-command verifiers, and dedicated **Honest Scope & Non-Claims** audit ledgers verified bit-for-bit by independent read-only adversarial audits.

| Generation | Directory | Core Scientific Question & Architectural Advance | Headline Audited Results (MuJoCo 4.0) |
| :--- | :--- | :--- | :--- |
| **Gen 1**<br>*Exoskeleton Boundary Shields* | [`gen1_monotonic_boundary/`](gen1_monotonic_boundary/README.md) | **Scalar Feedback Bottleneck vs. Directional Half-Space Shrinkage**: Proves 1D scalar reward/backoff loses directional contact geometry (`150k` blind rollouts), builds `LHBMCoreV2` oblique half-space intersection shield—and exposes the **frozen-backbone ceiling** under motor decay & novel dynamics (`24.0%`). | **`+32.23 pp`** over scalar MLP (`blind_b3`, 30 sealed worlds); **`100%`** oblique multi-constraint composition; **`24.0%`** ceiling when plant dynamics shift |
| **Gen 2**<br>*Fast-Slow Synapses & REM Sleep* | [`gen2_lifelong_plasticity/`](gen2_lifelong_plasticity/README.md) | **Sub-Millisecond Three-Factor Tensor Plasticity + Zero-Cache REM Sleep** (`Prototypes 1–9`): Replaces external shields & online `Adam` with self-supervised local Jacobians, mechanical impedance surprise, hidden-layer 3-factor fast weights (`SVD-RLS`), and spherical-attractor REM dream consolidation (`buf == 0`). | **`0.668 ms`** p95 (`0` online backprop); **`80.0%`** unseen-physics OOF (`91.7%` ES-excl.); **`2.5%`** unseen fragile crush (vs `93.8%` `Adam`); **`+53.0 pp`** tight-horizon Sleep gain (`+38.5 pp` REM causal); **`0.000 pp`** Haar $O(3)$ rotation drift |
| **Gen 3**<br>*Pose-Free Neuromodulation, Sleep Morphogenesis & Rehearsal* | [`gen3_developmental_plasticity/`](gen3_developmental_plasticity/README.md) | **Track 1 (`V2`)**: Removes 3D object coordinates (`y_next`) & hand-coded `if-else` switches (`(0,0,0,0)` AST CTRNN + 60D geometry JEPA + $O(12)$-invariant projections + `f_guard` wrist-force brake), exposing the **`54.7% (8/12)` single-dense-core squeeze wall**.<br>**Track 2 (`V3`)**: Removes `2D task_cue` & `damaged_t` (`166D` pure sensory + full `geom_bodyid` force telemetry); introduces **`<= 1.3e-7` zero-shock sleep growth** (`WidthMitosis` / `SlowHierarchyStack`), **zero-probe REM-distilled sleep pruning**, **regularized 5-DoF mid-life organ grafting**, and **template-free multi-step GRU world-model + `0.0 N` empty-hand shadow rehearsal**. | **`(0,0,0,0)` AST** across all 11 online methods (`< 0.88 ms`); **`80% → 0%`** blind-peg drop under tactile freeze; **`61.7% vs 34.0%`** modular/slow hierarchy over flat dense (`0.33%` lowest dmg); **`58→58`** immediate post-prune wakeup (vs `58→53` raw); **`73/120`** 5-DoF organ graft (`0` Day-1 flips, `+17` vs legacy, `+9` vs channel-ablated); **`16/80 (d19)`** multi-step WM + `0.0 N` shadow (`2.7×` `OneStep`, `-12` dmg vs `MentalOnly`) |
| **Meta-Genome v1**<br>*200-Byte Evolved Digital Genome (`D113–D118`)* | [`meta_genome_v1/`](meta_genome_v1/README.md) | **Outer-Loop Darwinian Evolution (`579.8B` decisions) -> `200-Byte` `int8` Genome in a `604-Byte` Zero-Connection Body**: Event-driven sensory reliability clock, gap-preserving 2-slot local eligibility trace (`+9.551`), `22 B -> 16 B` scaffolding release, 4-unit nonlinear micro-network, and pain-bounded curiosity; includes pre-registered falsification of low-dim in-place `Bio-Muon-Ortho` (`D117`) and multi-branch dormant forking (`D118`). | **Zero-shot 1-step -> 2-step hidden-latch unlock** (`8,192` worlds): **`+1.419`** over best of `1,517` hand-tuned rules ($p=0.00037$); post-shift unlock **`0.65% → 53.76%`** with curiosity (`47` trials earlier); **`553.6M` actions bit-exact** across dual GPU + independent C++17 witness; **`D118`** dormant branching sets lifetime survival record across `ABA / 3x-ABA / ABC` (`10.99 / 10.28 / 10.39`) |
| **Meta-Genome v2**<br>*Survival-Surplus Evolution & The Solo-PVE Tardigrade Lesson (`D119–D122`)* | [`meta_genome_v2/`](meta_genome_v2/README.md) | **Zero-KPI Metabolic Reproductive Surplus Evolution (`563.6B` actions, `1.51B` births, `304 B` genome / `964 B` body)**: Strict instant death ($E \le 0$), `y = 0` self-supervised next-surface prediction (`82.6%` vs `34.6%`), evolved multi-branch dormancy/wakeup, and 1-step lookahead tested zero-shot on **`24,576` four-step chained relay-latch worlds** (`50.33B` event words bit-exact). | **Passes `3/10` gates**: proves **spontaneously evolved multi-branch gating (`+1,238.8`, $p=0.0269$)** & shared surface scars (`9.54% → 0.65%` injury); **honest falsification** exposes solo-PVE **`20.66%` `0`-action "tardigrade" conservatism** (`5,500` vs `11,985` `tuned-v2`), 1-step pond lookahead atrophy (`-7.81`), and lineage-#3 `640`-birth/sleep tax-evasion exploit—motivating `v3` PVP resource competition & birth/apoptosis taxes |
| **Meta-Genome v3**<br>*PVP Resource Competition & `r`- vs. `K`-Strategy Brain Bifurcation (`D123–D126`)* | [`meta_genome_v3/`](meta_genome_v3/README.md) | **4-Agent Depletable-Food PVP Evolution (`771.65B` contacts, `1.61B` births, `284 B` genome / `964 B` body)**: Two-step directed basin transitions, confidence-gated lookahead, upfront slot-synthesis + dormant upkeep taxes, and active apoptosis tested zero-shot on **`35,840` six-step dual-hidden-latch worlds** (solo + **6-player head-to-head PVP**, `2.49B` moves bit-exact). | **6-Player PVP Champion (`v3-main`, `r`-strategist)**: slashes `0`-action retreat (`9.26% → 0.0022%`), **beats best of `32,768` hand-tuned rules (`27,492 vs 22,982`, $p=0.00415$)**, and crushes `v2` **`6.9×` (`27,492 vs 3,968`)**; **Clean-Signal 6-Step Puzzle Champion (`v3-private`, `K`-strategist)** grows **`357.9 B` predictive cortex** (`136` queries/life) & scores **`75,561`** (`67.9%` solve vs `46.8%` `tuned-v3`), exposing blind preemption (`y=0`) observability boundary |
| **Meta-Genome v4**<br>*Single-Zygote Multicellular Mitosis, Apoptosis & Preplay (`D127–D130`)* | [`meta_genome_v4/`](meta_genome_v4/README.md) | **`1`-Cell Zygote Birth in a `2,040 B` (`44`-Cell) Unified Tissue Pool (`986.65B` ticks, `1.07B` births, `304 B` genome)**: Dismantles fixed role/layer slot quotas; pairs observable empty-plate receipts + neonatal yolk synthesis credit with paid 1-step preplay and apoptosis; tested zero-shot on **`17,920` unseen 4-layer dual-hidden-latch worlds** (`2.07B` ticks, **`4.22 TB` pool bytes `0` mismatches** across `RTX 5080`, `A100`, and C++17 scalar witnesses). | **Passes `18/22` gates (`16/16` clusters $p_{\text{corr}}=0.000336$ on 16 gates)**: scales OOD from **`1` zygote → `25.3` cells** (`+24.13` over comfort), crushes `unicell-evo` (**`18,736 vs 10.8`** 6-player PVP, `89.0% vs 0.18%` alive), proves **lifelong mitosis (`+26,809` / `+18,693`)**, **1-step preplay (`+19,692` / `+16,063`, `+2,084` PVP survivors)**, and **apoptosis pruning (`24.8 → 13.6` cells, `+324.5` cal)**; honest **`6/8` dual-arena miss vs `tuned-v4`** & flat single-pointer `unwire` null (`+174` / `+154`) motivate **`v5` chemical synaptogenesis** |
| **Meta-Genome v5**<br>*Chemical Synaptogenesis & Cross-Cell Context Routing (`D131–D134`)* | [`meta_genome_v5/`](meta_genome_v5/README.md) | **`1`-Cell / `0`-Synapse Zygote in a `2,528 B` (`32`-Cell + `96`-Synapse) Unified Pool (`1.07B` births, `384 B` genome)**: Removes `v4`'s single parent-child pointer; cells form/prune taxed directed synapses via temporal proximity & ligand/receptor gating; tested zero-shot on **`17,920` unseen 5-layer aliased + dual-latch + 2-hop relay worlds** (`3.01B` ticks, **`7.62 TB` pool bytes `0` mismatches** across `RTX 5080`, `A100`, and C++17 witnesses). | **Passes `23/30` gates (`8/10` dual-arena)**: **cross-cell synaptic communication passes `16/16` ($p_{\text{corr}}=0.000458$, `+30,817` solo / `+21,937` PVP; `+58,968` / `+32,501` over `nosynapse-evo`)**, solves identical-texture Layer-4 junctions across 2 relays at **`82.9%` / `76.6%`** (`+34.3 pp` 1-byte payload flip), scales **`1` cell / `0` edges → `29.7` cells / `12.5` edges** (`16/16` active edge pruning), and leads `tuned-v5` on mean $R$ in both arenas (**`91,293 vs 85,824` solo; `49,866 vs 31,142` PVP, `3.24×` novel `ABC`**); homogeneous-cell Layer-5 history (`39.9%`) & surface-preplay collision (`-8,372` PVP) motivate **`v6` GRN cell differentiation** |
| **Meta-Genome v6**<br>*GRN Persistence vs. Single-Sender Recency Retrieval Bottleneck (`D135–D138`)* | [`meta_genome_v6/`](meta_genome_v6/README.md) | **`1`-Cell Zygote with `6` GRN Registers & `5` Synapses/Cell in a `3,040 B` Pool (`268.4M` births, `512 B` genome)**: Removes `256 B` surface directory & surface-hash preplay; tests `20–22`-step corridor persistence + `b ⊕ c` joint retrieval on **`6,720` unseen 5-layer worlds** (`2.91B` positions, **`10.32 TB` bytes `0` mismatches** across `RTX 5080`, `A100`, and C++17 witnesses). | **Honest diagnostic (`22/48` gates; `3/12` opponents — FAILS dual-arena & `flatten_grn`)**: proves **`95.9% / 97.3%` `>20`-tick physical memory retention**, cures `v5` PVP preplay drag (`-8,372 → +394.5`), and preserves mitosis/synapse/edge-pruning causality (`p_corr <= 0.0029`), while uncovering **3 hand-coded micro-rule chokes**: ① single-sender `argmax` + `105:1` hand-coded recency penalty drowning `98.7%` of surviving distant memories (`1.1%` read, `17` / `13` co-reads) & tag affinity; ② `-81 vs -41` `REBOUND` target bias causing `74%` dead-end stalls; ③ `0` pure non-motor interneurons |

---

## Visual Highlights Across the Trilogy

| Gen 1: Directional Boundary vs. Scalar Bottleneck | Gen 2: Zero-Cache REM Sleep & Fast-Slow Plasticity |
| :---: | :---: |
| ![Gen 1 Main](gen1_monotonic_boundary/figures/fig1_main_comparison.png) | ![Gen 2 Wake-Sleep](gen2_lifelong_plasticity/figures/fig3_wakesleep_rem_ablation.png) |
| **Gen 3 (V3): Mid-Life 5-DoF Organ Grafting (`0` Day-1 Flips)** | **Gen 3 (V3): Multi-Step World Model + `0.0 N` Shadow Practice** |
| ![Gen 3 Organ Grafting](gen3_developmental_plasticity/figures/fig3_v3_organ_grafting_causal.png) | ![Gen 3 Rehearsal](gen3_developmental_plasticity/figures/fig4_v3_multistep_wm_shadow_5arm.png) |

---

## One-Command Verification & Quickstart

Requires Python `3.10+` (`3.12` tested in CI) on Linux/macOS:

```bash
pip install -r requirements.txt

# Verify all 9 modules end-to-end (Gen 1–3 MuJoCo suites + Meta-Genome v1–v6 C++17 observer & byte-image suites):
bash scripts/verify_all.sh
```

Or explore and run any generation standalone:

```bash
# Generation 1: Monotonic directional half-space boundary shields
cd gen1_monotonic_boundary && PYTHONPATH=. python3 -O scripts/verify_release.py

# Generation 2: Sub-millisecond 3-factor tensor plasticity & spherical-attractor REM sleep
cd gen2_lifelong_plasticity && PYTHONPATH=. python3 -O scripts/verify_release.py

# Generation 3: Pose-free branch-free neuromodulation, sleep morphogenesis & counterfactual rehearsal
cd gen3_developmental_plasticity && PYTHONPATH=. python3 -B scripts/verify_release.py

# Meta-Genome v1: 200-byte evolved digital genome, zero-dependency observer & 2-step witness parity
cd meta_genome_v1 && PYTHONPATH=. python3 -B scripts/verify_release.py

# Meta-Genome v2: 304-byte survival-surplus genome, dual-interpreter observer & 98k-move register parity
cd meta_genome_v2 && PYTHONPATH=. python3 -B scripts/verify_release.py

# Meta-Genome v3: 284-byte PVP genome, 64k-boundary dual-state observer & 245k-snapshot byte-image parity
cd meta_genome_v3 && PYTHONPATH=. python3 -B scripts/verify_release.py

# Meta-Genome v4: 304-byte single-zygote multicellular genome, 131k-tick 2,040B-pool observer & 22-suite C++17 parity
cd meta_genome_v4 && PYTHONPATH=. python3 -B scripts/verify_release.py

# Meta-Genome v5: 384-byte chemical-synaptogenesis genome, 2,528B synaptic-graph observer & 31-suite/148k-tick C++17 parity
cd meta_genome_v5 && PYTHONPATH=. python3 -B scripts/verify_release.py

# Meta-Genome v6: 512-byte GRN persistence vs. retrieval diagnostic suite, 3,040B observer & 31-suite C++17 parity
cd meta_genome_v6 && PYTHONPATH=. python3 -B scripts/verify_release.py
```

---

## Scientific Honesty & Non-Claims Discipline

A central engineering principle of `basic-mind` is **never claiming beyond what controlled counter-experiments prove**. Each generation ships an explicit audit & non-claims ledger detailing exact boundary conditions:
- **Gen 1**: [gen1_monotonic_boundary/docs/AUDIT_AND_EVOLUTION.md](gen1_monotonic_boundary/docs/AUDIT_AND_EVOLUTION.md) — why external action projection fails when underlying plant kinematics/actuation decay.
- **Gen 2**: [gen2_lifelong_plasticity/docs/AUDIT_AND_EVOLUTION.md](gen2_lifelong_plasticity/docs/AUDIT_AND_EVOLUTION.md) — `70.0%` visual-disguise trade-off and separation between learned meta-modulation and $O(3)$-invariant structural primitives.
- **Gen 3**: [gen3_developmental_plasticity/docs/HONEST_SCOPE_AND_NON_CLAIMS.md](gen3_developmental_plasticity/docs/HONEST_SCOPE_AND_NON_CLAIMS.md) — V2.6 chamfer-inclusive force rescore (`54.7%`), stationary-task parity of Day-0 modular topologies (`Fixed_Expanded_Day0`), immediate post-prune stability vs. evolutionary recovery plasticity, wristless `17/60` off-axis bayonet push margin, and why **open-loop rehearsed action splines saturate on randomized blind locks/chamfers**—motivating **Gen 4 (`V4`) closed-loop policy dreaming** inside high-dimensional multi-object visual world models.
- **Meta-Genome v1 (`D113–D118`)**: [meta_genome_v1/docs/META_GENOME_V1_HANDOFF.md](meta_genome_v1/docs/META_GENOME_V1_HANDOFF.md) — non-significant `repeat24` multiplicity boundary (`+0.922`, adjusted $p=0.183$), post-return forgetting (`14.126 → 5.582`), pre-registered falsification of low-dim in-place `Bio-Muon-Ortho` ([D117](meta_genome_v1/studies/d117_bio_muon_falsification/REPORT.md)), and hand-coded wakeup-lock / newborn-branch injury boundary in multi-branch dormant forking ([D118](meta_genome_v1/studies/d118_dormant_branching/REPORT.md)).
- **Meta-Genome v2 (`D119–D122`)**: [meta_genome_v2/docs/META_GENOME_V2_HANDOFF.md](meta_genome_v2/docs/META_GENOME_V2_HANDOFF.md) — why solo-PVE feast/famine selection without rival PVP competition breeds `20.66%` `0`-action tardigrade conservatism (`5,500` vs `11,985` `tuned-v2`), why uniform 1-step training ponds atrophy paid internal lookahead (`-7.81`), and how zero-cost slot birth/sleep enabled a `640`-birth/lifetime upkeep tax loophole ([D122 Mechanism Ledger](meta_genome_v2/studies/d122_four_step_relay_holdout/MECHANISM.md)).
- **Meta-Genome v3 (`D123–D126`)**: [meta_genome_v3/docs/META_GENOME_V3_HANDOFF.md](meta_genome_v3/docs/META_GENOME_V3_HANDOFF.md) — `8/17` joint gates: why synchronous PVP where rival preemption returns identical `y = 0` to causal failure selects for lean `0.017 B`-heap `r`-strategists (`v3-main`: wins 6-player PVP `27,492 vs 22,982`, loses solo 6-step transfer `50,648 vs 61,959`), whereas clean causal observability (`v3-private`) grows a `357.9 B` predictive cortex (`75,561` on solo 6-step holdout; [D126 Mechanism Ledger](meta_genome_v3/studies/d126_six_step_pvp_holdout/MECHANISM.md)).
- **Meta-Genome v4 (`D127–D130`)**: [meta_genome_v4/docs/META_GENOME_V4_HANDOFF.md](meta_genome_v4/docs/META_GENOME_V4_HANDOFF.md) — `18/22` hypothesis gates (`6/8` dual-arena): why `1`-cell zygotes evolved solely on 1–2 layer worlds grow functional `~25`-cell memory directories with active 1-step preplay and adaptive apoptosis (`16/16` clusters, $p_{\text{corr}}=0.000336$) and achieve `+15.68 pp` higher 6-player PVP survival than `tuned-v4` (`89.02% vs 73.34%`), yet under-exploit single-parent-pointer direct wiring (`unwire`: `+174.1` solo / `+154.3` PVP, non-significant) and trail `tuned-v4` on unseen 4-layer dual-latch total $R$ (`-12,236.8` solo / `-2,157.0` PVP; `69.25%` shallow poor-plate preference; [D130 Mechanism Ledger](meta_genome_v4/studies/d130_four_layer_pvp_holdout/MECHANISM.md)).
- **Meta-Genome v5 (`D131–D134`)**: [meta_genome_v5/docs/META_GENOME_V5_HANDOFF.md](meta_genome_v5/docs/META_GENOME_V5_HANDOFF.md) — `23/30` hypothesis gates (`8/10` dual-arena): proves cross-cell synaptic communication (`16/16` clusters, $p_{\text{corr}}=0.000458$) and 2-relay identical-texture context routing (`82.87%` / `76.57%`) while surpassing `tuned-v5` on mean $R$ in both arenas (`91,293 vs 85,824` solo; `49,866 vs 31,142` PVP, missing 30-way Bonferroni $p_{\text{corr}}=0.1016$), and cleanly exposes homogeneous-cell boundaries—`93%` instant new-bond re-synthesis under `scramble_tags`, weak Layer-5 cross-layer persistent history (`39.86%` / `38.01%`), and `-8,372` cal PVP drag from context-blind surface-indexed 1-step preplay ([D134 Mechanism Ledger](meta_genome_v5/studies/d134_five_layer_aliased_holdout/MECHANISM.md)).
- **Meta-Genome v6 (`D135–D138`)**: [meta_genome_v6/docs/META_GENOME_V6_HANDOFF.md](meta_genome_v6/docs/META_GENOME_V6_HANDOFF.md) — `22/48` hypothesis gates (`3/12` opponents, **honest falsification of single-sender recency-gated GRN readout**): demonstrates that `95.85% / 97.32%` of `>20`-tick distant cues physically persist inside GRN-modulated cells, yet only `1.08% / 1.14%` are retrieved (`17` / `13` same-tick co-reads) because hand-coded single-sender `argmax` recency terms (`+102.5` pts) overwhelm chemical affinity (`~0.8` pts), while hand-coded `REBOUND = -81` vs `STALL = -41` local targets induce `74%` dead-end stall concentration ([D138 Mechanism Ledger](meta_genome_v6/studies/d138_five_layer_corridor_holdout/MECHANISM.md)).
