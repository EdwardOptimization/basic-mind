#!/usr/bin/env python3
"""Generate clean 6-panel scientific figure for Omni-11 (Expansion x Compression Tension + L1 x L3 Co-Scaling)."""
import json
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
    arms = ["A_ExpandOnly_NoCompress", "B_CompressOnly_StarvedCap", "C_Omni11_ExpandCompress"]
    labels = ["A: Expand Only\n(No Compress)", "B: Compress Only\n(Starved Cap)", "C: Omni-11\n(Expand x Compress)"]
    colors = ["#4c78a8", "#e45756", "#2ca02c"]
    pairs = ["8x8", "16x16", "32x24", "64x48", "256x96", "4096x128"]
    sc = summ["coscaling72"]

    fig, axs = plt.subplots(2, 3, figsize=(16.8, 9.4), dpi=160)
    fig.suptitle(
        "Omni-11: Expansion x Compression Adversarial Tension — Zero-Shot Compositional Abstraction & L1 x L3 Co-Scaling (cap=8..4096)",
        fontsize=13.0, fontweight="bold", y=0.98
    )

    # Panel 1: ZERO-SHOT UNSEEN (Color, Shape) Combinations (2.0s & Held-Out 3.5s!)
    ax = axs[0, 0]
    x = np.arange(3); w = 0.25
    vs  = [summ["arms"][a]["seen_comp_2s"]*100 for a in arms]
    vu2 = [summ["arms"][a]["unseen_comp_2s"]*100 for a in arms]
    vu3 = [summ["arms"][a]["unseen_comp_35s"]*100 for a in arms]
    b1 = ax.bar(x - w, vs,  w, label="Seen 6 Combos (2.0s)", color="#9ecae1")
    b2 = ax.bar(x,     vu2, w, label="UNSEEN 3 Combos (2.0s, Held-Out!)", color="#2b8cbe")
    b3 = ax.bar(x + w, vu3, w, label="UNSEEN 3 Combos (3.5s, Held-Out!)", color="#2ca02c")
    for bars in (b2, b3):
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5, f"{bar.get_height():.1f}%",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 114); ax.set_ylabel("Blind Accuracy (%)")
    ax.set_title("1. Compression -> Zero-Shot Unseen (Color x Shape)")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.6, loc="upper left")

    # Panel 2: Silent Thinking Depth (Color Hop 0 vs Shape Hop 1) & Column Compression
    ax = axs[0, 1]
    hc = [summ["arms"][a]["hops_color"] for a in arms]
    hs = [summ["arms"][a]["hops_shape"] for a in arms]
    b1 = ax.bar(x - 0.17, hc, 0.34, label="Ask COLOR (Silent Hops)", color="#ff7f0e")
    b2 = ax.bar(x + 0.17, hs, 0.34, label="Ask SHAPE (Silent Hops)", color="#9467bd")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05, f"{bar.get_height():.2f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 2.6); ax.set_ylabel("Mean Silent Hops (u_throat == 0.0)")
    ax.set_title("2. Closed-Loop Attribute Switching (Color vs Shape)")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

    # Panel 3: Irreducible Concepts (Old + Mid-Life New) & Column Compression Ratio
    ax = axs[0, 2]
    io = [summ["arms"][a]["irr_old_acc"]*100 for a in arms]
    inw = [summ["arms"][a]["irr_new_acc"]*100 for a in arms]
    ct = [summ["arms"][a]["cols_total"] for a in arms]
    b1 = ax.bar(x - 0.17, io, 0.34, label="Irreducible Old (irr 0..2)", color="#2b8cbe")
    b2 = ax.bar(x + 0.17, inw, 0.34, label="Mid-Life Novel (irr 3)", color="#2ca02c")
    for i, cval in enumerate(ct):
        ax.text(i, 4.0, f"{cval:.1f} cols", ha="center", va="bottom", fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#666", alpha=0.88))
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 114); ax.set_ylabel("Blind Accuracy (%)")
    ax.set_title("3. Expansion vs Compression Balance (+Total Cols)")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

    # Panel 4: ZERO-RETRAIN L1 x L3 CO-SCALING (72 Lifelong Objects!)
    ax = axs[1, 0]
    xi = np.arange(len(pairs))
    a72 = [sc[p]["all72_acc"]*100 for p in pairs]
    w1r = [sc[p]["wave1_retention"]*100 for p in pairs]
    ax.plot(xi, a72, "o-", lw=2.5, ms=7.5, color="#2ca02c", label="All 72 Objects (12 Waves, 0 Revisit)")
    ax.plot(xi, w1r, "s--", lw=2.0, ms=6.5, color="#1f77b4", label="Wave-1 Retention (after 11 waves)")
    for i, v in enumerate(a72):
        ax.text(i, v + 2.2, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#2ca02c")
    ax.set_xticks(xi); ax.set_xticklabels(pairs, fontsize=8.5)
    ax.set_xlabel("Co-Scaled (L3_cap x L1_cap) — SAME 552 B DNA, ZERO Retrain!")
    ax.set_ylabel("Blind Accuracy (%)"); ax.set_ylim(0, 105)
    ax.set_title("4. L1 x L3 Co-Scaling Shatters Omni-10 Ceiling!")
    ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="upper left")

    # Panel 5: Sample-Efficiency Scaling on Unfamiliar Wave 12
    ax = axs[1, 1]
    w2s = [sc[p]["wave12_2shot_acc"]*100 for p in pairs]
    w4s = [sc[p]["wave12_4shot_acc"]*100 for p in pairs]
    ax.plot(xi, w2s, "o-", lw=2.4, ms=7.5, color="#ff7f0e", label="Wave-12 After ONLY 2 Exposures")
    ax.plot(xi, w4s, "s-", lw=2.4, ms=7.5, color="#9467bd", label="Wave-12 After 4 Exposures")
    for i, v in enumerate(w2s):
        ax.text(i, v + 2.2, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#d95f02")
    ax.set_xticks(xi); ax.set_xticklabels(pairs, fontsize=8.5)
    ax.set_xlabel("Co-Scaled (L3_cap x L1_cap) — ZERO Retrain!")
    ax.set_ylabel("Wave-12 Accuracy (%)"); ax.set_ylim(0, 105)
    ax.set_title("5. Sample-Efficiency Scaling (Fewer Exposures!)")
    ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="upper left")

    # Panel 6: Active L1 & L3 Columns Grown Past Omni-10's 30.7 Wall!
    ax = axs[1, 2]
    l1u = [sc[p]["l1_used"] for p in pairs]
    l3u = [sc[p]["l3_used"] for p in pairs]
    b1 = ax.bar(xi - 0.18, l1u, 0.36, label="Active L1 Columns", color="#6baed6")
    b2 = ax.bar(xi + 0.18, l3u, 0.36, label="Active L3 Columns", color="#2ca02c")
    ax.axhline(30.7, ls="--", color="#d62728", lw=1.2, label="Omni-10 Fixed-L1 Wall (30.7 cols)")
    for bar in b2:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5, f"{bar.get_height():.0f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#2ca02c")
    ax.set_xticks(xi); ax.set_xticklabels(pairs, fontsize=8.5)
    ax.set_xlabel("Co-Scaled (L3_cap x L1_cap)"); ax.set_ylabel("Active Columns Grown")
    ax.set_title("6. Hierarchical L1 x L3 Growth Past 30.7 Wall")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8, loc="upper left")

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    out_png = FIG / "omni11_expansion_compression_scaling.png"
    plt.savefig(out_png)
    print(f"[PLOT] Saved -> {out_png}")


if __name__ == "__main__":
    main()
