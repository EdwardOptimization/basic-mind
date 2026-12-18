# How much can one fixed program do with more cells?

[中文研究索引](index.zh-CN.md) · [49P 逐项结果](phase49p.md) · [Source](../../homogeneous_zygote_v5/phase49p_capcost/) · [Tables](../../results/homogeneous_zygote_v5/phase49p_capcost/) · [Gen 5](../../README.md)

**49P confirmed a capacity gain and an energy trade-off.** With the same [5,571 bytes of hand-written weights](../../results/homogeneous_zygote_v5/phase49p_capcost/HandLocalOp.bin), 36 cells had room for cues that 16 cells missed. This helped on questions that required those cues. On questions both sizes could already answer, the smaller system reached food sooner. The larger system needed repeated use of the shared rule to recover its extra cost.

## What changed on a new question?

Each world has two contexts. In the first, the agent samples all 24 items. In the second, it samples one of them again. That repeated item reveals whether food and poison **keep or swap roles** across the whole set. For any other item the agent must combine its first encounter with both observations of the repeated item. An independent-label environment gives identical demonstrations, then draws the remaining outcomes independently. The side of the food changes independently of the rule.

For each unseen question, track A starts from the same post-demonstration snapshot. Success requires survival, at least 16 food intakes in 48 ticks and no poison in the final 16 ticks. `P0` also requires zero delivered negative feedback during the test.

| Items | Cells | Recheck P0 | Newly covered questions | Extra successes |
|---:|---:|---:|---:|---:|
| 2 | 1 → 4 | 54.69% → 100% | 256 / 256 | 116 |
| 8 | 4 → 16 | 68.07% → 100% | 668 / 1,024 | 327 |
| 24 | 4 → 16 | 49.61% → 76.07% | 534 / 1,024 | 271 |
| 24 | 16 → 36 | 76.07% → 100% | 454 / 1,024 | 245 |

In the last comparison, **both sizes got all 570 jointly covered questions right**. All 245 additional successes came from the 454 newly covered questions. The gain was **23.93 percentage points** with a simultaneous 95% interval of **[18.79, 29.06]**. [Questions and matched coverage](../../results/homogeneous_zygote_v5/phase49p_capcost/fresh/coverage_pairs.csv) · [Aggregate intersections](../../results/homogeneous_zygote_v5/phase49p_capcost/fresh/intersections.csv)

## When does capacity pay for itself?

Track B presents 23 unseen questions in sequence, retaining the cells' states and the body's energy. The apparatus resets position, velocity and the previous energy change between questions. Each response gets 48 ticks followed by two paid dark ticks. Construction, upkeep, movement, food and poison all enter the balance. The initial 876 ticks include the 25 demonstrations and dark periods.

![The mean energy difference turns positive from question 4. Its simultaneous lower bound stays positive from question 6.](payback.svg)

| Recheck comparison | Energy difference | Simultaneous 95% interval |
|---|---:|---:|
| 36 minus 16, after one question | −32.07 | [−43.65, −20.49] |
| 36 minus 16, after all 23 questions | +219.85 | [209.15, 230.56] |
| Size advantage under a shared rule minus that under independent outcomes | +302.61 | [270.15, 335.07] |
| 36 cells versus a single-cell clone billed for 36, after 23 questions | +1,836.51 | [1,819.32, 1,853.71] |

The table uses the [six planned payback contrasts](../../results/homogeneous_zygote_v5/phase49p_capcost/dev/intervals.csv) and the [locked recheck subset](../../results/homogeneous_zygote_v5/phase49p_capcost/fresh/intervals.csv). The plot uses a separate correction across [all 23 checkpoints](../../results/homogeneous_zygote_v5/phase49p_capcost/fresh/recovery.csv). It shows the recheck mean staying positive from question 4 and its lower bound staying positive from question 6. The median world needed 8.5 questions. With independent outcomes, 36 cells finished **82.76 energy units behind** 16.

A post hoc check of the states before each question explains the gain. In every recheck history, 16 cells had the item and the cross-context relation available for 15 questions. Across these, 36 cells earned 358.74 less. Across the other eight they earned 623.63 more. The initial energy deficit after the demonstration window was 45.04. These three terms sum to the 219.85 advantage, up to rounding.

## Did it take less experience?

The answer depends on what is counted. For 80% reliability, at least 205 of 256 histories must survive and meet the recovery criterion on **every** question. These are integer budgets from the [full-birth distributions](../../results/homogeneous_zygote_v5/phase49p_capcost/fresh/budgets.csv).

| Delivered events through question 23 | 16 cells | 36 cells |
|---|---:|---:|
| Negative events in all windows | 10 | 0 |
| Sum of separately truncated prefixes, ending at each 16th food intake | 355 | 345 |
| All previous windows and the final prefix | 863 | 883 |
| Same count including 25 demonstration events | 888 | 908 |
| All test windows in full | 883 | 907 |

Early arrival at food produced additional positive feedback. **The total event budget increased.** The two planned tests for an average reduction of at least eight events were inconclusive in development (7.922, interval [7.438, 8.405]). Neither qualified for confirmation. The [selection record](../../results/homogeneous_zygote_v5/phase49p_capcost/RECHECK_LOCK.public.json) kept the other three of five units.

## What can readers infer?

- Both panels used 128 independent base worlds. A world contributes one paired observation after averaging questions and both signs of the common rule. The 256 sign variants and 1,024 questions do not act as independent samples.
- Each cell uses the same program. A designer sets the grid size. The controller averages cell outputs and pays for each cell. The result concerns this one-dimensional two-context environment. Automatic discovery of the rule, autonomous growth, natural selection and broader transfer remain open.
- [48E](phase48e.md) tested trained controllers too. The seven automatic units missed their joint targets in development. In its recheck, the upper bound for the single-item control was 16.62 points against a 10-point ceiling. The hand-built result from that panel remains descriptive. **49P used fresh, sign-balanced worlds and kept the program frozen.** It leaves the 48E ruling in place.
- Under the misleading demonstration in 49P, the 36-cell controller's first choice was wrong on all 5,888 recheck questions. It still recovered every time. Eventual feeding alone gives little evidence about correcting the prior.

## Reproduce the checks offline

From `gen5_homogeneous_zygote/` with Python 3.10+ and NumPy, run

```bash
python3 -B scripts/verify_studies.py
python3 -IB scripts/verify_capacity.py
```

The first command checks the [public file hashes](artifacts.sha256), relative links, [source inventory](variants.csv) and plot. The second regenerates the frozen hand program, checks all 19 program records against the training endpoints, reads individual episode ledgers, and recomputes 107 interval rows, the 23-point curves, coverage, energy and the continuous feedback budgets. It also checks the post hoc 15/8 decomposition from saved states. No simulator, training, network, GPU or laboratory checkout is needed.

[Data formats and release scope](data.md) · [Chronological index, 11B–49P](index.zh-CN.md) · [Original archive fingerprints](seals.csv)
