#!/usr/bin/env python3
"""Generate clean 6-panel scientific figure for Omni-10 (Unified Isomorphic Cortex + Zero-Retrain Scaling Law)."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def main():
    with open(RES / "summary.json") as f:
        summ = json.load(f)
    arms = ["A_SmallCap_Cap8", "B_Partitioned_L1", "C_Omni10_Unified_Iso"]
    labels = ["A: Starved\n(cap=8)", "B: Split L1\n(V1|A1)", "C: Omni-10\n(Unified L1)"]
    colors = ["#e45756", "#4c78a8", "#2ca02c"]
    caps = [8, 16, 32, 64, 256, 4096]
    sc = summ["scaling72"]

    fig, axs = plt.subplots(2, 3, figsize=(16.5, 9.4), dpi=160)
    fig.suptitle(
        "Omni-10: Unified Multimodal Isomorphic Cortex (0/15 Banned Tokens) + Zero-Retrain Growth Scaling Law (cap=8..4096)",
        fontsize=13.2, fontweight="bold", y=0.98
    )

    # Panel 1: Zero-Retrain Scaling Law — Lifelong 72-Object Continual Accuracy & Wave-1 Retention
    ax = axs[0, 0]
    xi = np.arange(len(caps))
    a72 = [sc[str(c)]["all72_acc"] * 100 for c in caps]
    w1r = [sc[str(c)]["wave1_retention"] * 100 for c in caps]
    ax.plot(xi, a72, "o-", lw=2.5, ms=7.5, color="#2ca02c", label="All 72 Objects (12 Waves, 0 Revisit)")
    ax.plot(xi, w1r, "s--", lw=2.0, ms=6.5, color="#1f77b4", label="Wave-1 Retention (after 11 waves)")
    for i, v in enumerate(a72):
        ax.text(i, v + 2.2, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#2ca02c")
    ax.set_xticks(xi); ax.set_xticklabels([str(c) for c in caps])
    ax.set_xlabel("Cortical Column Capacity cap (SAME 536 B DNA, ZERO Retrain!)")
    ax.set_ylabel("Blind Accuracy (%)"); ax.set_ylim(0, 108)
    ax.set_title("1. Zero-Retrain Lifelong Continual Scaling (72 Objs)")
    ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="lower right")

    # Panel 2: Sample-Efficiency Scaling — Wave-12 Unfamiliar Concept Few-Shot Learning
    ax = axs[0, 1]
    w2s = [sc[str(c)]["wave12_2shot_acc"] * 100 for c in caps]
    w4s = [sc[str(c)]["wave12_4shot_acc"] * 100 for c in caps]
    ax.plot(xi, w2s, "o-", lw=2.4, ms=7.5, color="#ff7f0e", label="Wave-12 After ONLY 2 Exposures")
    ax.plot(xi, w4s, "s-", lw=2.4, ms=7.5, color="#9467bd", label="Wave-12 After 4 Exposures")
    for i, v in enumerate(w2s):
        ax.text(i, v - 6.5 if v > 15 else v + 3.0, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#d95f02")
    ax.set_xticks(xi); ax.set_xticklabels([str(c) for c in caps])
    ax.set_xlabel("Cortical Column Capacity cap (ZERO Retrain!)")
    ax.set_ylabel("Unfamiliar Wave-12 Accuracy (%)"); ax.set_ylim(0, 108)
    ax.set_title("2. Sample-Efficiency Scaling (Fewer Exposures!)")
    ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="lower right")

    # Panel 3: Dynamic Cortical Columns Grown Naturally vs Capacity
    ax = axs[0, 2]
    cu = [sc[str(c)]["cols_used"] for c in caps]
    bars = ax.bar(xi, cu, color="#2b8cbe", width=0.55)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f"{bar.get_height():.1f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xi); ax.set_xticklabels([str(c) for c in caps])
    ax.set_xlabel("Cortical Column Capacity cap"); ax.set_ylabel("Active L3 Columns Grown")
    ax.set_title("3. Self-Organizing Cortical Growth (O(1) Hash)")
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Unified Isomorphic L1 vs Partitioned L1 vs Starved Cap=8 (2.0s & Held-Out 3.5s)
    ax = axs[1, 0]
    x = np.arange(3); w = 0.34
    v2  = [summ["arms"][a]["ring_acc_2s"] * 100 for a in arms]
    v35 = [summ["arms"][a]["ring_acc_35s"] * 100 for a in arms]
    b1 = ax.bar(x - w/2, v2, w, label="2.0s Delay", color="#2b8cbe")
    b2 = ax.bar(x + w/2, v35, w, label="UNSEEN 3.5s (Held-Out!)", color="#2ca02c")
    ax.axhline(33.3, ls="--", color="#555", lw=1.1)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 112); ax.set_ylabel("Blind Accuracy (%)")
    ax.set_title("4. Unified Isomorphic L1 vs Split L1 & Cap=8")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

    # Panel 5: Exact-Hop Staircase (Unified Isomorphic Cortex)
    ax = axs[1, 1]
    ds = np.arange(3)
    for a, lbl, col, mk in zip(arms, ["A: Cap=8", "B: Split L1", "C: Omni-10 Unified"], colors, ["^", "s", "o"]):
        hs = [summ["arms"][a]["hops_d0"], summ["arms"][a]["hops_d1"], summ["arms"][a]["hops_d2"]]
        ax.plot(ds, hs, marker=mk, lw=2.3, ms=7.5, color=col, label=lbl)
    ax.plot(ds, ds, ls="--", color="#444", lw=1.2, label="Ideal (0, 1, 2)")
    ax.set_xticks(ds); ax.set_xticklabels(["Need 0 Hops", "Need 1 Hop", "Need 2 Hops"])
    ax.set_ylabel("Mean Silent Hops (u_throat == 0.0)")
    ax.set_title("5. Exact-Hop Inner-Critic Staircase")
    ax.set_ylim(-0.2, 3.6); ax.grid(alpha=0.25); ax.legend(fontsize=8)

    # Panel 6: Mid-Life Obj 6 Direct & Zero-Shot Thinking + Retention + OOD Silence
    ax = axs[1, 2]
    cats = ["Old Obj\nRetain", "New Obj 6\nDirect", "New Obj 6\n0-Shot Think", "Obj 7\nOOD Sil"]
    xc = np.arange(len(cats))
    for idx_a, (a, lbl, col) in enumerate(zip(arms, ["A: Cap=8", "B: Split L1", "C: Omni-10 Unified"], colors)):
        m = summ["arms"][a]
        vals = [m["vis_id_acc"]*100, m["new_obj_dir_acc"]*100, m["new_obj_think_acc"]*100, m["ood_silence"]*100]
        ax.bar(xc + (idx_a - 1)*0.25, vals, 0.25, label=lbl, color=col)
    ax.set_xticks(xc); ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 115); ax.set_ylabel("Score (%)")
    ax.set_title("6. Unified Cortex Skills & Zero-Shot Growth")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8, loc="lower right")

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    out_png = FIG / "omni10_isomorphic_scaling.png"
    plt.savefig(out_png)
    print(f"[PLOT] Saved -> {out_png}")


if __name__ == "__main__":
    main()
