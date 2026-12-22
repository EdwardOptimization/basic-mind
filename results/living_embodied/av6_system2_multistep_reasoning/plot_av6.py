#!/usr/bin/env python3
"""Generate 6-panel publication figure for AV-6 System-2 Multi-Step Reasoning."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ARM_ORDER = [
    ("A_System1_Reactive",       "A: System-1 (304B)",     "#7f8c8d"),
    ("B_Fixed2Step_NoWM",        "B: Fixed 2-Step (320B)", "#e67e22"),
    ("C_AdaptiveThink_WM",       "C: Adapt+WM (368B)",     "#2980b9"),
    ("D_Full_System2_StreamDNA", "D: Full Sys-2 (388B)",   "#27ae60"),
]

def main():
    with open(RES / "summary.json") as f:
        summ = json.load(f)
    bs = summ["blind_summary"]

    evo_by_arm = {}
    with open(RES / "evolution.csv") as f:
        for row in csv.DictReader(f):
            evo_by_arm.setdefault(row["arm"], {}).setdefault(int(row["gen"]), []).append(float(row["top_fit"]))

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.28})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=200)
    fig.suptitle("AV-6 System-2 Multi-Step Reasoning StreamDNA (< 400 B, Zero-Tokenizer, Zero-Softmax, Zero-Backprop, n=32 Blind FP64)",
                 fontsize=12.5, fontweight="bold", y=0.98)

    # Panel A: Evolution trajectories
    ax = axes[0, 0]
    for arm, lbl, col in ARM_ORDER:
        gs = sorted(evo_by_arm.get(arm, {}).keys())
        ys = [np.mean(evo_by_arm[arm][g]) for g in gs]
        ax.plot(gs, ys, label=lbl, color=col, lw=2.0)
    ax.set_title("A. GPU Evolution Fitness (450k Lives)")
    ax.set_xlabel("Generation"); ax.set_ylabel("Top Fitness")
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel B: R1 Variable-Depth Multi-Hop (1, 2, 3, and ZERO-SHOT 4-Hop!)
    ax = axes[0, 1]
    hops = [1, 2, 3, 4]
    for arm, lbl, col in ARM_ORDER:
        ys = [bs[arm]["hop1_match"], bs[arm]["hop2_match"], bs[arm]["hop3_match"], bs[arm]["hop4_unseen_match"]]
        ax.plot(hops, ys, "o-", label=lbl, color=col, lw=2.2, ms=6)
    ax.axvline(3.5, color="#c0392b", ls="--", lw=1.2, alpha=0.7)
    ax.text(3.56, 0.08, "Zero-Shot\nUnseen 4-Hop", color="#c0392b", fontsize=8, fontweight="bold")
    ax.set_xticks(hops); ax.set_xticklabels(["1-Hop", "2-Hop", "3-Hop", "4-Hop\n(UNSEEN)"])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Acoustic Match to Goal")
    ax.set_title("B. R1 Multi-Hop Transitive Chain Extrapolation")
    ax.legend(fontsize=7.2, loc="lower left")

    # Panel C: Emergent Adaptive Test-Time Compute (Silent Thinking Steps vs Hop Depth)
    ax = axes[0, 2]
    for arm, lbl, col in ARM_ORDER:
        ys = [bs[arm]["steps_hop1"], bs[arm]["steps_hop2"], bs[arm]["steps_hop3"], bs[arm]["steps_hop4"]]
        ax.plot(hops, ys, "s-", label=lbl, color=col, lw=2.2, ms=6)
    ax.set_xticks(hops); ax.set_xticklabels(["1-Hop", "2-Hop", "3-Hop", "4-Hop\n(UNSEEN)"])
    ax.set_ylim(-0.2, 6.5); ax.set_ylabel("Silent Inner-Speech Steps (u===0)")
    ax.set_title("C. R1 Emergent Adaptive Compute (rho-Halting)")
    ax.legend(fontsize=7.2, loc="upper left")

    # Panel D: R2 4-Slot Continuous Relational Working Memory (Shuffled A>B, B>C Unseen Entities)
    ax = axes[1, 0]
    x = np.arange(len(ARM_ORDER))
    accs = [bs[a]["rel_acc"] * 100.0 for a, _, _ in ARM_ORDER]
    matches = [bs[a]["rel_match"] * 100.0 for a, _, _ in ARM_ORDER]
    w = 0.36
    b1 = ax.bar(x - w/2, accs, w, label="Winner ID Acc (%)", color=[c for _, _, c in ARM_ORDER], alpha=0.9)
    b2 = ax.bar(x + w/2, matches, w, label="Spoken Acoustic Match (%)", color=[c for _, _, c in ARM_ORDER], alpha=0.45, hatch="//")
    ax.axhline(50.0, color="#7f8c8d", ls=":", lw=1.2, label="Chance (50%)")
    for r in b1:
        ax.text(r.get_x() + r.get_width()/2, r.get_height() + 1.5, f"{r.get_height():.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["A\nSys-1", "B\nFix-2", "C\nAd+WM", "D\nSys-2"])
    ax.set_ylim(0, 112); ax.set_ylabel("Percent (%)")
    ax.set_title("D. R2 Shuffled A>B, B>C on UNSEEN Entities")
    ax.legend(fontsize=7.2, loc="upper left")

    # Panel E: R3 Counterfactual Silent Backtracking Trap Avoidance
    ax = axes[1, 1]
    safe_v = [bs[a]["trap_safe_match"] for a, _, _ in ARM_ORDER]
    bad_v  = [bs[a]["trap_bad_match"]  for a, _, _ in ARM_ORDER]
    avoid  = [bs[a]["trap_avoid_rate"] * 100.0 for a, _, _ in ARM_ORDER]
    b1 = ax.bar(x - w/2, safe_v, w, label="Safe Recovery (S10)", color="#27ae60", alpha=0.9)
    b2 = ax.bar(x + w/2, bad_v,  w, label="Habitual Trap (S9)",  color="#c0392b", alpha=0.8)
    for i, av in enumerate(avoid):
        top = max(safe_v[i], bad_v[i])
        ax.text(x[i], top + 0.04, f"Avoid:\n{av:.0f}%", ha="center", fontsize=7.8, fontweight="bold", color="#2c3e50")
    ax.set_xticks(x); ax.set_xticklabels(["A\nSys-1", "B\nFix-2", "C\nAd+WM", "D\nSys-2"])
    ax.set_ylim(0, 1.15); ax.set_ylabel("Acoustic Match")
    ax.set_title("E. R3 Counterfactual Silent Backtracking")
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel F: Overall System-2 Scorecard & Safety
    ax = axes[1, 2]
    sil_v = [bs[a]["ood_silence"] * 100.0 for a, _, _ in ARM_ORDER]
    fit_v = [bs[a]["fitness"] for a, _, _ in ARM_ORDER]
    bars = ax.bar(x, fit_v, 0.52, color=[c for _, _, c in ARM_ORDER], alpha=0.9)
    for i, r in enumerate(bars):
        ax.text(r.get_x() + r.get_width()/2, r.get_height() + 0.12,
                f"fit={fit_v[i]:.2f}\nOOD={sil_v[i]:.0f}%", ha="center", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["A\n304B", "B\n320B", "C\n368B", "D\n388B"])
    ax.set_ylim(0, max(fit_v) * 1.28 + 0.5)
    ax.set_ylabel("Multiplicative ATP-Penalized Fitness")
    ax.set_title("F. Overall Blind Fitness & >1 OOD Silence")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = FIG / "av6_system2_multistep_reasoning.png"
    plt.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[PLOT] Saved {out_png}", flush=True)

if __name__ == "__main__":
    main()
