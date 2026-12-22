#!/usr/bin/env python3
"""Generate 6-panel publication figure for AV-7 Grand Unified System-2 + Curiosity + 4,096 SparseCortex."""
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
    ("A_System1_Passive",  "A: Sys-1 Passive (304B)",  "#7f8c8d"),
    ("B_AdaptWM_Passive",  "B: Adapt+WM Pass (368B)",  "#2980b9"),
    ("C_System2_Passive",  "C: Sys-2 Passive (388B)",  "#8e44ad"),
    ("D_GrandUnified_AV7", "D: Grand Unified (400B)",  "#27ae60"),
]

def main():
    with open(RES / "summary.json") as f:
        summ = json.load(f)
    bs = summ["blind_summary"]
    sc = summ["sparse_scale_512"]

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.28})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=200)
    fig.suptitle("AV-7 Grand Unified AV-StreamDNA (400 B, Zero-Freeze PGPE-ClipUp From Scratch: System-2 + WM + Backtrack + Curiosity + 4,096 Sparse)",
                 fontsize=11.6, fontweight="bold", y=0.98)

    # Panel A: R1 Multi-Hop Transitive Chain Extrapolation
    ax = axes[0, 0]
    hops = [1, 2, 3, 4]
    for arm, lbl, col in ARM_ORDER:
        ys = [bs[arm]["hop1_acc"]*100, bs[arm]["hop2_acc"]*100, bs[arm]["hop3_acc"]*100, bs[arm]["hop4_unseen_acc"]*100]
        ax.plot(hops, ys, "o-", label=lbl, color=col, lw=2.3, ms=6.2)
    ax.axvline(3.5, color="#c0392b", ls="--", lw=1.2, alpha=0.75)
    ax.text(3.55, 8, "Zero-Shot\nUnseen 4-Hop", color="#c0392b", fontsize=8, fontweight="bold")
    ax.set_xticks(hops); ax.set_xticklabels(["1-Hop", "2-Hop", "3-Hop", "4-Hop\n(UNSEEN)"])
    ax.set_ylim(-3, 108); ax.set_ylabel("Exact-Goal Acc (%)")
    ax.set_title("A. R1 Multi-Hop & Zero-Shot 4-Hop")
    ax.legend(fontsize=7.2, loc="lower left")

    # Panel B: R1 Emergent Adaptive Silent Compute
    ax = axes[0, 1]
    for arm, lbl, col in ARM_ORDER:
        ys = [bs[arm]["steps_hop1"], bs[arm]["steps_hop2"], bs[arm]["steps_hop3"], bs[arm]["steps_hop4"]]
        ax.plot(hops, ys, "s-", label=lbl, color=col, lw=2.3, ms=6.2)
    ax.set_xticks(hops); ax.set_xticklabels(["1-Hop", "2-Hop", "3-Hop", "4-Hop\n(UNSEEN)"])
    ax.set_ylim(-0.2, 5.5); ax.set_ylabel("Silent Steps (u===0)")
    ax.set_title("B. R1 Emergent Adaptive Compute")
    ax.legend(fontsize=7.2, loc="upper left")

    # Panel C: R2 4-Slot Continuous Relational WM (Unseen Entities)
    ax = axes[0, 2]
    x = np.arange(len(ARM_ORDER))
    accs = [bs[a]["rel_acc"]*100 for a, _, _ in ARM_ORDER]
    matches = [bs[a]["rel_match"]*100 for a, _, _ in ARM_ORDER]
    w = 0.36
    b1 = ax.bar(x - w/2, accs, w, label="Winner Acc (%)", color=[c for _, _, c in ARM_ORDER], alpha=0.9)
    ax.bar(x + w/2, matches, w, label="Spoken Match (%)", color=[c for _, _, c in ARM_ORDER], alpha=0.45, hatch="//")
    ax.axhline(50.0, color="#7f8c8d", ls=":", lw=1.2)
    for r in b1:
        ax.text(r.get_x()+r.get_width()/2, r.get_height()+1.5, f"{r.get_height():.1f}%", ha="center", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["A\n304B", "B\n368B", "C\n388B", "D\n400B"])
    ax.set_ylim(0, 114); ax.set_ylabel("Percent (%)")
    ax.set_title("C. R2 Shuffled A>B, B>C (UNSEEN)")
    ax.legend(fontsize=7.2, loc="upper left")

    # Panel D: R3 Counterfactual Silent Backtracking
    ax = axes[1, 0]
    safe_v = [bs[a]["trap_safe_match"] for a, _, _ in ARM_ORDER]
    bad_v  = [bs[a]["trap_bad_match"]  for a, _, _ in ARM_ORDER]
    avoid  = [bs[a]["trap_avoid_rate"]*100 for a, _, _ in ARM_ORDER]
    ax.bar(x - w/2, safe_v, w, label="Safe (S10)", color="#27ae60", alpha=0.9)
    ax.bar(x + w/2, bad_v,  w, label="Trap (S9)",  color="#c0392b", alpha=0.8)
    for i, av in enumerate(avoid):
        ax.text(x[i], max(safe_v[i], bad_v[i]) + 0.04, f"Avoid:\n{av:.0f}%", ha="center", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["A\nPass", "B\nNoBT", "C\nSys2", "D\nAV-7"])
    ax.set_ylim(0, 1.18); ax.set_ylabel("Acoustic Match")
    ax.set_title("D. R3 Counterfactual Backtracking")
    ax.legend(fontsize=7.4, loc="upper left")

    # Panel E: R4 Autonomous rho-Curiosity Self-Directed Learning (16 Concepts, 24 Queries)
    ax = axes[1, 1]
    mast = [bs[a]["cur_mastered"] for a, _, _ in ARM_ORDER]
    cov  = [bs[a]["cur_coverage"]*100 for a, _, _ in ARM_ORDER]
    bars = ax.bar(x, mast, 0.52, color=[c for _, _, c in ARM_ORDER], alpha=0.9)
    for i, r in enumerate(bars):
        ax.text(r.get_x()+r.get_width()/2, r.get_height()+0.35,
                f"{mast[i]:.1f}/16\ncov={cov[i]:.0f}%", ha="center", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["A\nRand", "B\nRand", "C\nRand", "D\nCuriosity"])
    ax.set_ylim(0, 18.8); ax.set_ylabel("Mastered Concepts (/16)")
    ax.set_title("E. R4 Autonomous rho-Curiosity (24 Queries)")

    # Panel F: S512 Zero-Shot SparseCortex Scaling (cap = 64 -> 512 -> 4,096 on 512-Concept Lifelong Stream!)
    ax = axes[1, 2]
    caps = ["64", "512", "4096"]
    smast = [sc[c]["mastered_512"] for c in caps]
    scols = [sc[c]["active_cols"] for c in caps]
    b_sc = ax.bar([0, 1, 2], smast, 0.50, color=["#95a5a6", "#2980b9", "#27ae60"], alpha=0.9)
    for i, r in enumerate(b_sc):
        ax.text(r.get_x()+r.get_width()/2, r.get_height()+6,
                f"{smast[i]:.1f}/512\ncols={scols[i]:.0f}", ha="center", fontsize=8.0, fontweight="bold")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["cap=64\n(Dense)", "cap=512\n(Sparse)", "cap=4,096\n(Sparse)"])
    ax.set_ylim(0, max(smast)*1.28 + 30); ax.set_ylabel("Mastered / 512 Single-Pass Stream")
    ax.set_title("F. Zero-Shot SparseCortex 64 -> 4,096 Scaling")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = FIG / "av7_grand_unified_system2_carrier.png"
    plt.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[PLOT] Saved {out_png}", flush=True)

if __name__ == "__main__":
    main()
