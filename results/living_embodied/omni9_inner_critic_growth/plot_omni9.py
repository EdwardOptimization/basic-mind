#!/usr/bin/env python3
"""Generate clean 6-panel scientific figure for Omni-9."""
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
    arms = ["A_OpenLoop_Omni8", "B_ClosedLoop_NoInnerVoice", "C_Omni9_InnerCritic_Growth"]
    labels = ["A: Open-Loop\n(Omni-8)", "B: Critic Only\n(No Inner Voice)", "C: Omni-9\n(Inner Critic + Growth)"]
    colors = ["#4c78a8", "#e45756", "#2ca02c"]

    evo = {a: {} for a in arms}
    with open(RES / "evolution.csv") as f:
        for row in csv.DictReader(f):
            a, r, g = row["arm"], int(row["rep"]), int(row["gen"])
            evo[a].setdefault(r, []).append((g, float(row["top_fit"]), float(row["ring_2s"]) * 100.0))

    fig, axs = plt.subplots(2, 3, figsize=(16.5, 9.4), dpi=160)
    fig.suptitle(
        "Omni-9: Closed-Loop Inner-Voice Self-Critique + Live Mid-Life Cortical Growth (32 Blind FP64 Seeds, 0/13 FSM Tokens)",
        fontsize=13.5, fontweight="bold", y=0.98
    )

    # Panel 1: Evolution trajectory (Ring 2.0s accuracy across 748,800 lives!)
    ax = axs[0, 0]
    for a, lbl, col in zip(arms, ["A: Open-Loop (Omni-8)", "B: No Inner Voice", "C: Omni-9 Inner Critic"], colors):
        for r, pts in sorted(evo[a].items()):
            pts.sort()
            gs = [p[0] for p in pts]
            ys = [p[2] for p in pts]
            ax.plot(gs, ys, color=col, alpha=0.82 if r == 0 else 0.45, lw=2.0 if r == 0 else 1.2,
                    label=lbl if r == 0 else None)
    ax.axhline(33.3, ls="--", color="#555", lw=1.2, label="Open-Loop Ceiling (33.3%)")
    ax.axvline(45, ls=":", color="#888", lw=1.1)
    ax.set_title("1. Evolution: 3-Node Counterfactual Ring Acc (%)")
    ax.set_xlabel("Generation (5,760 lives/gen)"); ax.set_ylabel("Top Acc (%)")
    ax.set_ylim(0, 105); ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="upper left")

    # Panel 2: Blind 2.0s vs ZERO-SHOT UNSEEN 3.5s Delay (Held-out from fitness!)
    ax = axs[0, 1]
    x = np.arange(3); w = 0.34
    v2  = [summ["arms"][a]["ring_acc_2s"] * 100.0 for a in arms]
    v35 = [summ["arms"][a]["ring_acc_35s"] * 100.0 for a in arms]
    b1 = ax.bar(x - w/2, v2, w, label="2.0s Delay (~3.5s span)", color="#2b8cbe")
    b2 = ax.bar(x + w/2, v35, w, label="UNSEEN 3.5s (~5.0s, Held-Out!)", color="#2ca02c")
    ax.axhline(33.3, ls="--", color="#555", lw=1.2, label="Open-Loop Ceiling (33.3%)")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 112); ax.set_ylabel("Blind Accuracy (%)"); ax.set_title("2. Breaking Open-Loop 33.3% Wall + 3.5s Zero-Shot")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8, loc="upper left")

    # Panel 3: Exact-Hop Staircase (hops_d0 vs hops_d1 vs hops_d2)
    ax = axs[0, 2]
    ds = np.arange(3)
    for a, lbl, col, mk in zip(arms, ["A: Open-Loop", "B: No Inner Voice", "C: Omni-9 Inner Critic"], colors, ["s", "^", "o"]):
        hs = [summ["arms"][a]["hops_d0"], summ["arms"][a]["hops_d1"], summ["arms"][a]["hops_d2"]]
        ax.plot(ds, hs, marker=mk, lw=2.3, ms=7.5, color=col, label=lbl)
        if a == "C_Omni9_InnerCritic_Growth":
            for xi, hi in zip(ds, hs):
                ax.text(xi, hi + 0.14, f"{hi:.2f}", ha="center", color=col, fontweight="bold", fontsize=9)
    ax.plot(ds, ds, ls="--", color="#444", lw=1.2, label="Ideal Exact Depth (0, 1, 2)")
    ax.set_xticks(ds); ax.set_xticklabels(["Need 0 Hops", "Need 1 Hop", "Need 2 Hops"])
    ax.set_ylabel("Mean Silent Hops (u_throat == 0.0)")
    ax.set_title("3. Exact-Hop Inner-Critic Staircase")
    ax.set_ylim(-0.2, 3.6); ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="upper left")

    # Panel 4: Accuracy Breakdown by True Hop Distance (d=0, d=1, d=2)
    ax = axs[1, 0]
    w3 = 0.25
    for idx_a, (a, lbl, col) in enumerate(zip(arms, ["A: Open-Loop", "B: No Inner Voice", "C: Omni-9"], colors)):
        vals = [summ["arms"][a]["acc_hop0"]*100, summ["arms"][a]["acc_hop1"]*100, summ["arms"][a]["acc_hop2"]*100]
        bars = ax.bar(ds + (idx_a - 1)*w3, vals, w3, label=lbl, color=col)
        if idx_a == 2:
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f"{bar.get_height():.0f}%",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)
    ax.axhline(33.3, ls="--", color="#555", lw=1.1)
    ax.set_xticks(ds); ax.set_xticklabels(["0-Hop Trials", "1-Hop Trials", "2-Hop Trials"])
    ax.set_ylim(0, 112); ax.set_ylabel("Blind Accuracy (%)")
    ax.set_title("4. Accuracy by Required Hop Depth")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

    # Panel 5: LIVE MID-LIFE CORTICAL GROWTH (Obj 6 = "mi") -> ZERO-SHOT THINKING PLUG-IN!
    ax = axs[1, 1]
    w2 = 0.34
    od = [summ["arms"][a]["new_obj_dir_acc"]*100 for a in arms]
    ot = [summ["arms"][a]["new_obj_think_acc"]*100 for a in arms]
    cg = [summ["arms"][a]["cols_grown"] for a in arms]
    b1 = ax.bar(x - w2/2, od, w2, label="New Obj 6 Direct Naming", color="#ff7f0e")
    b2 = ax.bar(x + w2/2, ot, w2, label="New Obj 6 ZERO-SHOT Think (Held-Out!)", color="#2ca02c")
    ax.axhline(33.3, ls="--", color="#555", lw=1.1, label="Chance (33.3%)")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for xi, cval in zip(x, cg):
        ax.text(xi, 4.0, f"+{cval:.1f} cols", ha="center", va="bottom", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#666", alpha=0.85))
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 115); ax.set_ylabel("Accuracy (%)")
    ax.set_title("5. Mid-Life Growth (Obj 6) -> Zero-Shot Thinking!")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.8, loc="upper left")

    # Panel 6: Zero Catastrophic Forgetting + Selective OOD Silence + Emergent Turn-Taking
    ax = axs[1, 2]
    cats = ["Old Obj\nRetention", "Var-Tempo\nEcho", "Untaught Obj 7\nOOD Silence", "Turn-Take\n(Echo - Listen)"]
    xc = np.arange(len(cats))
    for idx_a, (a, lbl, col) in enumerate(zip(arms, ["A: Open-Loop", "B: No Inner Voice", "C: Omni-9"], colors)):
        m = summ["arms"][a]
        vals = [m["vis_id_acc"]*100, m["unseen_echo_cos"]*100, m["ood_silence"]*100,
                (m["turn_echo_prob"] - m["turn_listen_prob"])*100]
        ax.bar(xc + (idx_a - 1)*0.25, vals, 0.25, label=lbl, color=col)
    ax.set_xticks(xc); ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 115); ax.set_ylabel("Score (%)")
    ax.set_title("6. Zero Forgetting, Selective OOD & Turn-Taking")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8, loc="lower right")

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    out_png = FIG / "omni9_inner_critic_growth.png"
    plt.savefig(out_png)
    print(f"[PLOT] Saved -> {out_png}")


if __name__ == "__main__":
    main()
