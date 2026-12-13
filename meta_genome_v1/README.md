# `meta_genome_v1`: 200-Byte Evolved Digital Genome & Falsification Suite (`D113–D118`)

> **Track Overview ([North Star 2.0](../docs/NORTH_STAR_V2_DIGITAL_GENOME.md))**: Instead of pretraining a static adult policy, `meta_genome_v1` compresses an outer-loop evolutionary search of **`579.8 billion` lifetime decisions** (`D114`) into a **`200-byte` signed `int8` digital genome** (`v1_all.bin`: 16 independent evolutionary lineages × 200 bytes = `3,200 bytes`). Dropped into a **`604-byte` zero-connection blank body** with **zero `AdamW/Muon` and zero backpropagation**, the genome grows a two-layer local circuit (`264-byte` dynamic heap, `22 B -> 16 B` myelinated scaffolding compression) and transfers zero-shot from single-step contact worlds to **`8,192` unseen two-step hidden-latch unlock worlds** (`D116`).

---

## 1. Audited Results Summary (`D113–D118`, Sealed)

All studies below are **100% completed, sealed, and verified bit-for-bit** between GPU kernels (`RTX 5080` / `A100`) and zero-shared-header independent C++17 scalar witnesses (`mg1_alternate.h`).

| Study | Directory | Core Question & Protocol | Audited Verdict & Key Numbers |
| :--- | :--- | :--- | :--- |
| **`D113`** | [`studies/d113_primitives/`](studies/d113_primitives/REPORT.md) | Event-driven sensory reliability clock, gap-preserving 2-slot local eligibility trace, `22 B -> 16 B` scaffolding release (`264 B` heap / `604 B` body), throughput & bit-exact witness parity. | **`2.94B / 1.51B`** pure-kernel decisions/s (`RTX 5080` / `A100`); **`9.47M`** step-record fields bit-exact vs independent scalar implementation. |
| **`D114`** | [`studies/d114_outer_evolution/`](studies/d114_outer_evolution/REPORT.md) | Outer-loop Darwinian evolution across 6 single-step physical families (`16` lineages × `192` generations × `256` genomes × `384` bodies × `384` decisions = **`579.82B` decisions**); only `200 B` genome inherited across generations. | Retains active pain-bounded curiosity (`20.29%` exploratory choices); **`720/720`** non-timing arrays bit-identical across `RTX 5080` & `A100`; **`8.28B`** decisions re-verified on independent CPU witness. |
| **`D115`** | [`studies/d115_calibration_delivery/`](studies/d115_calibration_delivery/REPORT.md) | Sweeps `1,517` hand-engineered rule configurations (`14.32B` decisions) on single-step development worlds to lock the strongest `tuned` baseline; seals `v1_all.bin` and zero-dependency C++17 observer before touching the holdout domain. | `v1` beats `tuned` (`+0.415`), `blank` (`+7.060`), and `sham` (`+6.521`) across `49,152` unseen single-step worlds; seals SHA-256 `6d01eb92...d3b424a`. |
| **`D116`** | [`studies/d116_two_step_holdout/`](studies/d116_two_step_holdout/REPORT.md) | **Zero-shot causal structure transfer** to `8,192` unseen **two-step hidden-latch conditional unlock** worlds (`276.8M` trials; hidden route latch + path-dependent key with unannounced mid-life shift & return). | **Passes `3/4` hard gates (`7/8` pre-registered directions)**: beats `tuned` (**`+1.419`**, $p=0.00037$), `blank` (`+4.601`), `sham` (`+4.875`); post-shift 128-trial unlock jumps from **`0.65%` (`53/8192`) to `53.76%` (`4404/8192`)** with curiosity (`47.0` trials earlier); **`553.6M` actions (`8.86B` `uint32` fields) bit-exact** across `RTX 5080`, `A100`, and scalar witness. Exposes `14.126 -> 5.582` post-return forgetting. |
| **`D117`** | [`studies/d117_bio_muon_falsification/`](studies/d117_bio_muon_falsification/REPORT.md) | **Pre-registered 4-arm falsification** of candidate 5th conservation rule: low-dimensional in-place local anti-Hebbian orthogonal residual write (`Bio-Muon-Ortho`) under matched `604 B` state / `200 B` genome (`251.7M` actions). | **Cleanly FALSIFIED (`6/14` gates)**: despite `0.0000` direct in-place erasure (`v·Δ = 0`), bounded `int8` 3-synapse projection collapses `88.8%–90.1%` updates to zero, leaks `-3.34` via shared parent cells, and induces `36.4%` post-shift perseveration (losing recovery to `1/8` scalar stiffness `8.64 vs 10.16` and slowing shift adaptation `102.5 vs 80.0`). |
| **`D118`** | [`studies/d118_dormant_branching/`](studies/d118_dormant_branching/REPORT.md) | **Multi-branch dormant forking & wakeup** (`ABA`, `3x-ABA`, and anti-cheat novel `ABC`, `24,576` worlds, `10.87B` action fields bit-exact): lifts `exact = fit >= 512` single-slot lock so conflicting laws fork sibling slots without erasing dormant circuits. | **Full-lifetime survival record across all 3 panels** (`ABA: 10.99 vs 9.05`, `3x-ABA: 10.28 vs 7.10`, `ABC: 10.39 vs 8.81`; `16/16` lineages, $p=0.00018$; shift wait cut by `~50` trials, `99.1%` old circuits preserved). Passes `10/12` gates (short-window return `9.11 vs 10.23` due to hand-coded B-solve wakeup lock & `-1.16` newborn-slot hazard hits—motivating evolutionary control & 1-step internal lookahead in `v2`). |

---

## 2. The 200-Byte Genome Layout (`v1_all.bin` / `v1_seed0.bin`)

Each lineage in `observer/v1_all.bin` (`16 × 200 B`) contains **zero task weights, zero sensory prototypes, and zero optimizer state**—only local developmental & three-factor modulation coefficients in `[-32, 32]`:

| Byte Offset (Inclusive) | Function in `mg1::Brain` (`observer/mg1_cell.h`) | Ablation Impact on Held-Out 2-Step Domain (`D116`) |
| :--- | :--- | :--- |
| **`0–63`** (`64 B`) | `16 -> 4` clipped nonlinear hidden units (`Features::combine`) | Removing hidden layer drops net payoff by **`-0.930`** (`[-1.386, -0.485]`) |
| **`64–83`** (`20 B`) | Uncertainty-scaled active curiosity bonus head | Disabling post-shift curiosity drops 128-trial unlock from **`53.76%` to `0.65%`** |
| **`84–103`** (`20 B`) | Pain-imprinted hazard inhibition head | Reduces injury rate by **`0.775 pp`** ($p=0.000122$), trading off `-2.105` net payoff |
| **`104–143`** (`40 B`) | Dynamic mixing weights over two learned upstream parent banks | Clearing upstream responses drops **`-3.371`**; clearing gap eligibility drops **`-9.551`** |
| **`144–183`** (`40 B`) | Asymmetric positive/negative prediction-error write rates | Coupled with `22 B -> 16 B` scaffolding release & slot eviction (`+1.436` vs no-eviction) |
| **`184–199`** (`16 B`) | Local circuit birth request & eviction priority heads | Honest negative in fixed-slot `v1`: simple age eviction scores `+0.390` higher |

---

## 3. One-Command Verification

Requires Python `3.10+`, `numpy`, `pytest`, and a `C++17` compiler (`g++`):

```bash
# Run observer SHA-256 & trajectory self-test + D116 2-step hidden-unlock bit-exact C++ witness parity:
PYTHONPATH=. python3 -B scripts/verify_release.py
pytest -q tests/test_release.py

# Or run the zero-dependency standalone observer package directly (no NumPy/PyTorch/MuJoCo required):
python3 -B observer/mg1_shadow.py
```
