# `meta_genome_c4`: Route-A Positive Graduation Milestone — 4D Orthogonal Walsh-Hadamard Basis (`0` Crosstalk), Odd-Symmetric Split Eligibility (`19.35% → 2.05%` Repeat Reduction), Satisfaction-Gated Exploration, and `2.61×` 6-Player PVP Victory Over `tuned-c4` (`D167–D170`)

> **Stage-3 Route-A Positive Graduation Milestone ([North Star 2.0 §6.1–6.2](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: `meta_genome_c4` (`144-byte` signed `int8` genome shared across `16` unified cells inside a **`2,032-byte` zero-register-spill private pool**, `c4.i8` = `16 × 144 B`) cures `c3`'s half-wave rectifier (`max(pulse, 0)`) positive-lane dead zone and integer actor truncation via **vector-clipped 4D orthogonal Walsh-Hadamard modulation $\boldsymbol{\phi} = [\text{active}, r, l, r\cdot l/64]$**, **dual actor/critic Q7 sub-LSB remainder accumulators**, **context-value satisfaction-gated band exploration**, and **odd-symmetric split-role 3-factor eligibility** (`402.65M` births in `D168`; `64.55M` real force steps / `127.63M` positions verified bit-for-bit across `RTX 5080`, `A100 80GB`, and 30-thread `C++17` + `128` standalone observer streams at **`0` byte differences** in `~69m`).
>
> **Audited Scientific Outcome (`43 / 58` pre-registered gates passed — Passing ALL THREE Route-A Positive Graduation Gates)**:
> 1. **Direct `2.61×` 6-Player Continuous PVP Victory Over `tuned-c4` + `4/4` Long-Corridor Working Memory Gates**:
>    - In **6-Player Continuous PVP** across unseen 5-zone inertial/viscous/shear-latch + `45`-step blank corridor + `>= 7`-step blank post-`c` flight worlds, `c4-main` **statistically significantly defeats `tuned-c4` (`4,206.10 vs 1,611.56` cal/birth — `2.61×`, `+2,594.54` cal, `13/16` clusters, strict 58-way Bonferroni $p_{\text{corr}} = 0.020355$, simultaneous lower bound `+816.76` cal; `75.81% vs 50.42%` lifetime survival; `113,612 vs 58,205` paid terminal bowls)** while simultaneously defeating **`unicell-evo` (`4,461 vs 232`, `19×`), `nosynapse-evo` (`4,435 vs 192`, `23×`), `nodiff-evo` (`4,075 vs 1,360`, $p_{\text{corr}} = 0.0407$), `blank-c4`, and `sham-c4` (`11/14` opponent gates)**!
>    - Passes **`4/4` Long-Corridor Continuous Working Memory Gates**: `opposite_b = 55.05%` ($p_{\text{corr}} = 0.03186$, climbing to **`79.32%`** in final 5 laps) Solo & **`56.97%`** ($p_{\text{corr}} = 0.002655$, climbing to **`84.78%`** in final 5 laps) PVP; same-history `remote_only_cut` drops `per_lap` by **`-29.33 pp` Solo (`+9,446.70` cal, `16/16`, $p_{\text{corr}} = 0.000885$)** and **`-33.19 pp` PVP (`+3,885.46` cal, `16/16`, $p_{\text{corr}} = 0.000885$)**.
> 2. **Elimination of `c3`'s Positive-Lane Rectifier Dead Zone (`19.35% → 2.05%`) & `0 / 25,236` Cross-Cue Crosstalk**:
>    - Post-error wrong-branch repeats in positive-$y$ lanes drop **`9.4×` from `19.35%` (`196/1,013` in `c3`) to `2.05%` (`21/1,023` in `c4`)**, matching negative-$y$ lanes (`3.50%`, overall **`12.81% → 2.80%`**; and **`0.49%` (`10/2,058`)** whenever in-band lateral steering integral $\neq 0$).
>    - Vector-clipped 4D Walsh-Hadamard updates produce **`0 / 25,236` non-zero cross-cue gain or value crosstalk** across saturated combinations, while satisfaction-gated exploration (`ungated`: **`+4,344.42` cal Solo / `+1,996.46` cal PVP**, $p_{\text{corr}} \le 0.00354$), delayed traces (`instant`: **`+4,127.67 / +1,611.87` cal**), GRN differentiation (`flatten_grn`: **`+5,405.82 / +2,663.93` cal**), refractory recruitment (`no_refractory`: **`+1,776.34 / +1,079.56` cal**), homeostatic relaxation (`no_relax`: **`+2,172.07 / +733.41` cal**), Solo mid-lap pain protection (`mid_damage_saved`: **`+6.95` cal**, $p_{\text{corr}} = 0.00354$), and `100%` (`1,531/1,531`) dual cell+edge apoptosis (`+70.27` cal) all pass strict causal ablation!
> 3. **Honest Scope & Efference-Copy Insight Carried Into Route B ([D170 Mechanism Ledger](studies/d170_four_way_continuous_holdout/MECHANISM.md))**:
>    - In Solo (`13,227.63 vs 16,340.04`), `tuned-c4` still leads (`-3,112.41` cal), and `49 / 50` remaining inner-lane repeats occur when `f.steer[1] == 0` while total actuator lateral thrust (`dot8(w) + brake != 0`) is non-zero—providing a direct design law for 3D MuJoCo Route B (`Phase 7D`): negative-surprise repulsion traces must include total executed actuator thrust alongside zero-initialized residual branches.

---

## 1. Audited Results Summary (`D167–D170`, Sealed)

| Study | Directory | Core Question & Protocol | Audited Verdict & Key Numbers |
| :--- | :--- | :--- | :--- |
| **`D167`** | [`studies/d167_odd_walsh_primitives/`](studies/d167_odd_walsh_primitives/REPORT.md) | `2,032 B` (`16`-cell continuous `8D -> 2D` policy + vector-clipped 4D Walsh-Hadamard basis + Q7 actor/critic sub-LSB carry + satisfaction gate + odd-symmetric split eligibility, `0`-spill CUDA kernel) body & `144 B` DNA. | **`87/87`** C++17 + ASan/UBSan assertions (`+y <-> -y` exact odd mirror symmetry, `0` saturated 4D crosstalk, zero inner-lane overshoot, **`31/32` final-8-lap 4-way delayed accuracy** vs `9/32` mute & `6/32` instant). |
| **`D168`** | [`studies/d168_four_way_pvp_evolution/`](studies/d168_four_way_pvp_evolution/REPORT.md) | True-parallel dual-GPU evolution (`84` lineages `5080` + `44` `A100` + `4` C++17 canaries) across `128` lineages × `256` gens (**`402.65M` births** in 4-player continuous PVP; sole fitness $R$). | `1,024` canary gens `0` diffs; `cue_split_chance` rises `0.242 -> 0.812`, `td_plus` escapes `c3`'s `1..2` floor to median **`70.5`** (`16/16 > 2`), stabilizing `1.00` motor + `1.02` silent cell + `1.02` synapse. |
| **`D169`** | [`studies/d169_calibration_observer/`](studies/d169_calibration_observer/REPORT.md) | Parallel `32,768`-genome grid sweep per founder (`33.55M` births) across solo + 4-player continuous PVP; freezes `c4.i8` (`2,304 B`), `FROZEN.json`, and zero-dependency C++17 observer (`cmg4_shadow.py`). | Freezes `16 × 10 × 144 B` deployment bank and standalone C++17 observer (`64` dev streams + tamper rejections, `0` diffs) prior to generating `D170` holdout terrain. |
| **`D170`** | [`studies/d170_four_way_continuous_holdout/`](studies/d170_four_way_continuous_holdout/REPORT.md) | **Zero-shot 4-way continuous 5-zone holdout** (`7,152` worlds, `5.07B` positions / `2.54B` real actions, `64.55M` force steps C++17 full-pool checks + `128` observer streams `0` diffs). | **Passes `43/58` gates (`~69m` runtime — Route-A Graduation)**: **6-Player PVP beats `tuned-c4` `2.61×` (`4,206 vs 1,612`, $p_{\text{corr}}=0.0204$)** & `unicell / nosynapse / nodiff`; **`4/4` memory gates** (`55.05% / 56.97%` `opposite_b`, `-> 79.3% / 84.8%`); positive-lane repeats **`19.35% -> 2.05%`**. |

---

## 2. One-Command Verification

Requires Python `3.10+`, `pytest`, and a `C++17` compiler (`g++`):

```bash
# Run standalone C++17 continuous observer replay + D167 87-assertion odd-symmetric Walsh-Hadamard suite + D170 Route-A graduation audit:
PYTHONPATH=. python3 -B scripts/verify_release.py
pytest -q tests/test_release.py

# Or run the zero-dependency standalone continuous observer directly (Python stdlib + C++17 only):
python3 -I -B observer/cmg4_shadow.py
```
