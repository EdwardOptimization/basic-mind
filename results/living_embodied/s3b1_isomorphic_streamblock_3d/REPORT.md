# S3-B1 | Spinal movement survived selection. Delayed recall failed.

The frozen Isomorphic champions moved in the requested direction when the spinal cord received a direct intent. They produced essentially no control after a neutral Go pulse. FlatTau behaved similarly. Ungated System-1 moved during both silence and Go. All three arms scored zero strict passes and zero credited unseen-cue silence at width 64.

![Six-panel blind comparison](figures/s3b1.png)

## Native blind examination

Each body and arm averages three champions on 32 paired life seeds. Maxima are over all included lives. K combines two signed linear velocity components with signed yaw rate. A denotes Isomorphic, B FlatTau and C System-1. The replay score uses noise-free spinal drive during binding. Tail uses the last two seconds of each noisy A1 bout.

| Body | Arm | Replay K | Tail K | K 2.5 s | K 4.5 s | Cosine | Strict | Quiet RMS | Quiet max | U |
|---|---|---|---|---|---|---|---|---|---|---|
| quad | A | 0.1301 | 0.01792 | -6.541e-12 | 1.278e-13 | 0.0002141 | 0 | 5.174e-08 | 3.562e-06 | 0.9979 |
| quad | B | 0.1327 | 0.01878 | 6.987e-11 | 7.61e-11 | 0.001646 | 0 | 2.905e-07 | 0.0003623 | 0.9962 |
| quad | C | 0.1236 | 0.01165 | -0.0008359 | -0.0001684 | -0.01956 | 0 | 0.4838 | 0.9995 | 0.9944 |
| crawler | A | 0.09316 | -0.02813 | 1.143e-10 | 2.642e-12 | 2.555e-07 | 0 | 4.538e-08 | 2.869e-06 | 0.9931 |
| crawler | B | 0.1088 | -0.01759 | 5.837e-15 | 2.478e-15 | 1.081e-11 | 0 | 6.095e-08 | 2.449e-05 | 0.9934 |
| crawler | C | 0.08571 | -0.03409 | -0.0009834 | -0.003937 | -0.005095 | 0 | 0.4965 | 0.9987 | 0.9926 |
| hex | A | 0.1763 | 0.06794 | -8.631e-13 | 7.055e-13 | -3.093e-05 | 0 | 5.299e-08 | 3.89e-06 | 0.9977 |
| hex | B | 0.1821 | 0.06554 | 3.123e-14 | 1.124e-14 | -7.359e-06 | 0 | 5.349e-07 | 0.0008891 | 0.9979 |
| hex | C | 0.1751 | 0.05874 | 0.005665 | 0.004359 | 0.02718 | 0 | 0.4657 | 0.9978 | 0.9967 |

The positive replay score survived transfer to Hex12. A descriptive breakdown on the same verified trajectories shows positive translation as well as turning. Yaw contributes the largest numerical term. These metrics alone do not demonstrate sustained gait. The noisy tail can even be negative on Crawler6.

| Body | Arm | X (m/s) | Y (m/s) | Yaw (rad/s) | Replay K |
|---|---|---|---|---|---|
| quad | A | 0.09031 | 0.04799 | 0.2519 | 0.1301 |
| quad | B | 0.09347 | 0.04493 | 0.2597 | 0.1327 |
| quad | C | 0.07329 | 0.05477 | 0.2429 | 0.1236 |
| crawler | A | 0.05437 | 0.03752 | 0.1876 | 0.09316 |
| crawler | B | 0.05943 | 0.03755 | 0.2293 | 0.1088 |
| crawler | C | 0.05687 | 0.03267 | 0.1676 | 0.08571 |
| hex | A | 0.09216 | 0.04523 | 0.3916 | 0.1763 |
| hex | B | 0.08241 | 0.05006 | 0.414 | 0.1821 |
| hex | C | 0.08091 | 0.04135 | 0.4029 | 0.1751 |

## Prediction and selectivity

The table divides the two mean RMS values with a 1e-12 denominator offset. Per-life ratios are in raw records. Near zero, a ratio close to one is uninformative. The locked silence criterion also requires familiar Go RMS at least .10 and at least twice unseen RMS. Prediction R² uses uncentered energy across the entire sensory bus. A negative value means larger squared error than outputting zeros.

| Body | Arm | Go | Unseen | Ratio | Credit | R² fam | R² unseen | Err fam | Err unseen | Gap |
|---|---|---|---|---|---|---|---|---|---|---|
| quad | A | 2.357e-08 | 2.359e-08 | 0.9989 | 0 | -17.65 | -17.45 | 2.387 | 2.34 | -0.04663 |
| quad | B | 4.798e-07 | 2.823e-07 | 1.699 | 0 | -12.27 | -15.77 | 2.428 | 2.776 | 0.3479 |
| quad | C | 0.4918 | 0.4933 | 0.9969 | 0 | -8.498 | -8.975 | 1.994 | 2.26 | 0.2664 |
| crawler | A | 2.65e-08 | 2.592e-08 | 1.022 | 0 | -25.4 | -23.17 | 2.211 | 2.152 | -0.05949 |
| crawler | B | 7.464e-08 | 7.464e-08 | 1 | 0 | -8.322 | -11.93 | 2.155 | 2.555 | 0.4003 |
| crawler | C | 0.5048 | 0.5046 | 1 | 0 | -3.724 | -5.794 | 1.777 | 2.094 | 0.3171 |
| hex | A | 2.327e-08 | 2.328e-08 | 0.9998 | 0 | -16.93 | -16.83 | 2.491 | 2.467 | -0.02343 |
| hex | B | 5.894e-07 | 5.876e-07 | 1.003 | 0 | -15.65 | -19.84 | 2.672 | 3.062 | 0.3903 |
| hex | C | 0.4733 | 0.4735 | 0.9997 | 0 | -7.754 | -7.582 | 1.933 | 2.073 | 0.1404 |

Gate 0 established that sampled genomes could pass both thresholds. The evolutionary objective did not require preserving reconstruction. In particular A101 had much larger prediction errors than the other two A champions. A positive surprise gap in some arms did not produce selective control.

## Width and causal controls

| Body | Arm | K at 32 | K at 64 | K at 128 |
|---|---|---|---|---|
| quad | A | 5.504e-12 | -6.541e-12 | -1.906e-12 |
| quad | B | 2.638e-14 | 6.987e-11 | 1.047e-10 |
| quad | C | -0.0007686 | -0.0008359 | 0.002039 |
| crawler | A | -3.525e-11 | 1.143e-10 | -1.996e-11 |
| crawler | B | -1.69e-11 | 5.837e-15 | -1.612e-17 |
| crawler | C | 0.00105 | -0.0009834 | -0.001771 |
| hex | A | 2.062e-12 | -8.631e-13 | -3.985e-12 |
| hex | B | 1.724e-16 | 3.123e-14 | -7.153e-11 |
| hex | C | -1.146e-05 | 0.005665 | -0.0007158 |

| Body | Intact A | NoPlastic | WrongCue | DoubleScale |
|---|---|---|---|---|
| quad | -6.541e-12 | 0 | 5.135e-12 | -6.541e-12 |
| crawler | 1.143e-10 | 0 | 1.575e-11 | 1.143e-10 |
| hex | -8.631e-13 | 0 | -2.266e-12 | -8.631e-13 |

The same 616 bytes were used at all widths. NoPlastic disabled both learning and exploration. WrongCue shifted the six exam cues by two while leaving the scoring axes fixed. DoubleScale reproduced intact A metrics and trajectory digests exactly. With near-zero intact K the ablations cannot demonstrate successful memory.

## Morphogen audit

Slow denotes the endpoint with smaller leak. Ratio is max alpha divided by min alpha. The last three columns are mean absolute differences over 64 positions for predictive, motor and critic envelopes. Opposite endpoint polarities and large variation in leak ranges preclude a consistent polarity claim.

| Champion | Endpoint | Min | Max | Ratio | Shunt | Pred–out | Pred–crit | Out–crit |
|---|---|---|---|---|---|---|---|---|
| A101 | L_slow | 0.6919 | 0.98 | 1.416 | 22.59 | 0.2316 | 0.1871 | 0.08413 |
| A202 | L_slow | 0.01235 | 0.3559 | 28.82 | 16.16 | 0.2318 | 0.1796 | 0.3293 |
| A303 | R_slow | 0.0015 | 0.003409 | 2.273 | 19.68 | 0.4724 | 0.32 | 0.7924 |

Effective synaptic responses below use pre=.25, prediction=0 and weight=0. The rate-scaled cell outputs precede the activity-dependent inverse norm. The full probes, spatial curves and discrete time constants are in [synapse.csv](results/synapse.csv), [spatial.csv](results/spatial.csv) and [morphogen.csv](results/morphogen.csv).

| Champion | Target | Prediction | Pred step | Command step |
|---|---|---|---|---|
| A101 | -1 | 0 | -0.0217 | -0.01045 |
| A101 | 1 | 0 | -0.04639 | -0.02235 |
| A202 | -1 | 0 | -0.011 | -0.01336 |
| A202 | 1 | 0 | 0.0135 | 0.0164 |
| A303 | -1 | 0 | -0.0127 | -0.009778 |
| A303 | 1 | 0 | -0.01909 | -0.0147 |

## Statistical and scientific interpretation

Of [192 paired exact tests](results/paired_holm.csv), 48 survived global Holm correction. The comparisons use 32 life draws conditional on these nine champions. They do not establish generality across evolutionary seeds. On every body A replay exceeded .05 and familiar R² fell below .30 after correction. A delayed K versus zero and intact versus WrongCue both had adjusted p=1 on all three bodies. No corrected K test supported delayed recall, width improvement or transfer of delayed recall.

The fitness equation explains how a controller can score positively with no delayed response. At K_delay=0, a replay score of .13 and U=1 still earn .0195. A negative delay score reduces that value. Silence and novelty affect only the positive delay term. This provides an incentive compatible with the observed inactivity. These data cannot identify the gate, command binding or cortical state as the sole cause.

## Protocol and reproducibility

The [initial lock](LOCK.initial.md) contains Gate 0, timing, scoring and inference decisions. The [priors ledger](PRIORS_LEDGER.md) records the inherited cell and the pre-lock recurrence adjustment. The RTX 5080 ran 192 candidates across four worlds per training body per generation. Training accounting including the retry allowance was 3983.76 seconds (66.4 minutes).

The first launch stopped at C202 generation 3 on one Warp iteration warning. The original seven completed runs were retained. C202 restarted from its original seed. Both remaining runs finished at the original 12 iterations with no fallback. The first two scores differed across launches. GPU physics is therefore not claimed to replay bitwise. See [retry policy](RETRY.md), [first log](results/first_attempt.log) and [restart log](results/retry.log).

The [nine frozen champions](LOCK.md) passed post-freeze parity on both locked 500-tick histories, worst absolute error 4.96e-6. Hex12 was opened only after clearance. The C++17 verifier replays 864 selection and 4320 blind trajectories. Digests include substep positions and velocities, tick controls, cortical activation, surprise and gate outputs. It also reconstructs all 540 optimizer updates from the recorded fitness inputs and independently checks paired differences and exact Wilcoxon–Holm calculations. Full per-champion measurements are in [summary.csv](results/summary.csv). To verify from this directory run

```bash
source env.sh
"$PY" verify.py
sha256sum -c checksums.sha256
```
