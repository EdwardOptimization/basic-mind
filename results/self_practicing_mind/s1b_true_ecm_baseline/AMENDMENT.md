# Post-lock corrections

The original lock and frozen.json are unchanged. After formal launch an invalid descriptive keyword in analysis.py prevented parsing. The locked file is analysis.locked.txt. verify.py checks the exact one-line fix. Simulation never imported analysis.

After seeing the tables I found a counting error. LOCK.md says ten tests per body, but actually enumerates eleven (2 + 2 + 6 + 1). The full enumeration is retained with Holm over 22 in results/locked_22.csv. To implement the requested 20, family.py treats recruitment as a per-seed hard requirement and keeps all continuous comparisons including both comparator probes. The corrected 20-test Holm family is in results/contrasts.csv. This choice was made after unsealing. Both versions are independently verified. No claim based solely on the smaller family is treated as confirmatory.
