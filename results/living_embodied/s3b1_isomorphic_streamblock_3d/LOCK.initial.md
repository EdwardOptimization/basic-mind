# S3-B1 pre-training protocol

Only Quad8 and Crawler6 are accessible at lock. All artifacts live under S3-B1. The 616-byte architecture and developmental priors are in PRIORS_LEDGER.md and the locked sources. Each generation uses 192 antithetic candidates (96 pairs), four life draws per body, common draws across arms, fresh per generation. Seed formula is 1000000 + 1000 × run seed + 10 × zero-based gen + 4 × body index + world. A is isomorphic, B clamps only leak slopes, C disables the gate. All three use seeds 101, 202, 303, width 64. PGPE-ClipUp runs 25 generations with phi fixed and 35 free. Training stops at 90 minutes.

At 50 Hz with four solver steps, six shuffled 300-tick A1 bouts have no internal resets. We record each final 100-tick tail as a secondary check. K_walk_child is the 12-second nonplastic spinal replay across six fresh 100-tick physical intent bouts with no exploration, concurrent with A2 cortical binding. Each is followed by 20 ticks of neutral Go or distractor prediction, totaling 720 ticks. Only observed self motion supervises command. Conditioning runs six 75-tick episodes with critic-only plasticity. Sparse +1 agreement or -1 disagreement checks movement (normalized self speed above .05) vs calm or Go. All learning and exploration end before examination.

Each familiar and unseen trial starts from reset. Cue spans ticks [0,25), distractor [60,80), Go [150,170) or [250,270) for long delay. Body, spinal and RMS reset at Go, retaining frozen weights and cortical v, SST and h. Observation spans 175 ticks including Go. Report upright-weighted mean signed physical projection K and cosine across six directions. Strict pass fraction requires each counted direction K>.01, cosine>.5 and pre-Go control RMS<.05. Report pooled pre-Go RMS and maximum, familiar Go RMS, both unseen Go RMS and silence fraction (each unseen RMS<.05 and familiar Go RMS>=.10 and >=twice that unseen RMS). Selectivity uses familiar / (pooled unseen + 1e-12). U_life is the fraction with vertical alignment positive. Prediction uses the first 25 ticks, R² = 1 - pooled squared residual / pooled squared input over all 16 channels. Surprise is the average per-tick relative error. These are whole-bus measures.

For means over worlds and bodies, w=max(0,K_walk_child), k=K_delay_25s, s=silent_u_rms, o=ood_u_rms and U=U_life. All arms and selection use

    k>0    U³ × (.15w + k × (.25 + .75 exp(-8s) × (.30 + .70 exp(-8o))))
    k<=0   U³ × (.15w + k)

At w=k=0 fitness is zero. Positive k with U>0 wins. The positive delay multiplier ranges from .25 to 1. The walking term alone can earn credit with zero delay performance.

Native FP64 selection uses seeds 2000000–2000007 on both bodies and means after generations 25,35,45,50,55,60. Earliest maximum wins. Lock all nine before checking both fixed 500-tick brain fixtures with max control error <1e-5. Only after locked clearance copy Hex12 from S3-B0. Blind paired draws 3000000–3000031 cover all three bodies at widths 32,64,128 and long delay at 64. A-only controls at 64 disable all plasticity and exploration, rotate familiar exam cues by +2 modulo 6, or double sensed velocities. No retraining.

One global family of 192 two-sided exact Wilcoxon signed-rank tests uses 32 paired draws after averaging the three evolution seeds within arm. Drop exact zeros, double midranks, enumerate signs by dynamic programming, apply Holm at .05. Per body, three arm pairs compare K, cosine, strict, pre-Go RMS, unseen silence rate, unseen RMS, uptime, surprise gap, walking, Go RMS, familiar R² and long K. For each arm compare K to zero, walking to .05, familiar R² to .30 and surprise gap to zero. Compare K for all three width pairs and short vs long. Compare A K against each control. Finally compare mean training-body K against Hex12 K per arm. Inference is conditional on the frozen champions.

## Gate 0

Both solvers gave U=1, K=0 with zero controls and zero overflows. A separate unpowered native check disables servo forces. Fixture differences for 48 permutations, external ±1000 and doubling units were zero. Static and direct reference checks passed. The initial A101 population was screened on seeds 711–714. The witness for each body/backend is the most upright among candidates jointly clearing walking >.05, R²>.30 and positive surprise gap. This tests feasibility only. Timing is in seconds per population per body. The budget estimate uses the mean, with a separate 12% margin on maxima. Full records follow.

quad passive 1.0 -2.2538883006314623e-33 warnings 0
crawler passive 1.0 5.48032042659501e-19 warnings 0
{
  "static": "PASS",
  "pop": 192,
  "worlds": 4,
  "quad": {
    "perm48": 0,
    "v": 0,
    "state": "c789aa197ee0a1b1a014a1a538699c11432703638f836cde6c1581ef162df2a1",
    "unit_tick1": 0.0,
    "unit_after": 0.0,
    "parity": [
      3.3371655767666653e-06,
      3.3371655767666653e-06,
      3.3371655767666653e-06
    ],
    "stress": [
      8.527263642144067e-06,
      8.527263642144067e-06,
      8.527263642144067e-06,
      8.348622596333899e-06,
      8.348622596333899e-06,
      8.348622596333899e-06
    ],
    "zero": [
      1.0,
      1.0,
      0.0,
      0.0
    ],
    "seconds": [
      3.8781297211535275,
      3.8879170580767095,
      3.8924225848168135
    ],
    "gpu": {
      "count": 32,
      "index": 85,
      "walk": 0.13265981525182724,
      "babble": 0.05533153598662466,
      "R2": 0.590711236000061,
      "fam": 0.6917803585529327,
      "ood": 0.7491375952959061,
      "U": 0.9990125745534897
    },
    "overflow": 0,
    "native": {
      "count": 39,
      "index": 49,
      "walk": 0.08036553657556687,
      "babble": 0.00423713684845118,
      "R2": 0.43453382907687144,
      "fam": 0.7904229944416766,
      "ood": 0.834658257175751,
      "U": 1.0
    }
  },
  "crawler": {
    "perm48": 0,
    "v": 0,
    "state": "c508044c5ec2dc0c9f17791173353c523b23fe37dca6b816f2fe998b6a2f65b7",
    "unit_tick1": 0.0,
    "unit_after": 0.0,
    "parity": [
      3.4592299062441434e-06,
      3.4592299062441434e-06,
      3.4592299062441434e-06
    ],
    "stress": [
      7.688528965113517e-06,
      7.688528965113517e-06,
      7.688528965113517e-06,
      9.791150589563702e-06,
      9.791150589563702e-06,
      9.812141163911825e-06
    ],
    "zero": [
      1.0,
      1.0,
      0.0,
      0.0
    ],
    "seconds": [
      3.7143106409348547,
      3.7187933223322034,
      3.7522671138867736
    ],
    "gpu": {
      "count": 16,
      "index": 116,
      "walk": 0.06442835181951523,
      "babble": 0.017811499536037445,
      "R2": 0.3204396218061447,
      "fam": 0.8548547476530075,
      "ood": 0.9082461446523666,
      "U": 0.9978007227182388
    },
    "overflow": 0,
    "native": {
      "count": 21,
      "index": 141,
      "walk": 0.05476215029686919,
      "babble": 0.0043607146884654755,
      "R2": 0.4866288475665803,
      "fam": 0.6721648034972465,
      "ood": 0.7814897100286939,
      "U": 1.0
    }
  },
  "estimate_min": 68.53152132360265,
  "upper_min": 77.05847216293216
}