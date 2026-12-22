#!/usr/bin/env python3
"""Six-panel scientific figure for Omni-6 True State-Machine-Free Continuous Unified Cortical Field."""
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

ARM_ORDER = ["A_Flat_Stateless", "B_Stateless_NoInnerLoop", "C_Omni6_Stateless_Field"]
SHORT = ["A: Flat\nStateless", "B: Stateless\nNo InnerLoop", "C: Omni-6 Stateless\nField (456 B)"]
COLORS = ["#7f8c8d", "#2980b9", "#16a085"]


def main():
    with open(RES / "summary.json") as f:
        summ = json.load(f)
    bs = summ["blind_summary"]

    evo_by_arm = {}
    with open(RES / "evolution.csv") as f:
        for row in csv.DictReader(f):
            a = row["arm"]; g = int(row["gen"]); tf = float(row["top_fit"])
            evo_by_arm.setdefault(a, {}).setdefault(g, []).append(tf)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=150)
    fig.suptitle("Omni-6 Great Slimdown: True State-Machine-Free 50 Hz Unified Cortical Field (ZERO Mode Booleans / FIFO / Clocks!)",
                 fontsize=12.5, fontweight="bold", y=0.98)

    ax = axes[0, 0]
    for arm, col, lbl in zip(ARM_ORDER, COLORS, ["A (Flat)", "B (No Loop)", "C (Omni-6 Field)"]):
        if arm in evo_by_arm:
            gs = sorted(evo_by_arm[arm].keys())
            ax.plot(gs, [np.mean(evo_by_arm[arm][g]) for g in gs], label=lbl, color=col, lw=2.2)
    ax.axvline(45, ls="--", color="#8e44ad", lw=1.2, alpha=0.8, label="Gen 45 Awakening (mu=0)")
    ax.set_title("1. Stateless Field Evolution (mu=0.0, ZERO Sign Priors)")
    ax.set_xlabel("Generation"); ax.set_ylabel("Top Fitness")
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8.5)

    ax = axes[0, 1]
    x = np.arange(3)
    id_f = [bs[a]["vis_id_acc"] * 100 for a in ARM_ORDER]
    id_o = [bs[a]["onset_id_acc"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.18, id_f, 0.34, label="Shifted 2D Full ID (%)", color="#2980b9")
    ax.bar(x + 0.18, id_o, 0.34, label="Consonant-Onset ID (%)", color="#c0392b")
    for i, (v1, v2) in enumerate(zip(id_f, id_o)):
        ax.text(i - 0.18, v1 + 2, f"{v1:.0f}%", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 2, f"{v2:.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 122); ax.set_ylabel("Accuracy (%)")
    ax.set_title("2. Stateless Shifted-2D RGB Vision -> Spoken CV")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[0, 2]
    ca = [bs[a]["chain_acc"] * 100 for a in ARM_ORDER]
    cc = [bs[a]["chain_cos"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.18, ca, 0.34, label="Stateless Chain Acc (%)", color="#16a085")
    ax.bar(x + 0.18, cc, 0.34, label="Spoken Answer Cos (%)", color="#9b59b6")
    for i, (v1, v2) in enumerate(zip(ca, cc)):
        ax.text(i - 0.18, v1 + 2, f"{v1:.0f}%", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 2, f"{v2:.0f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 125); ax.set_ylabel("Score (%)")
    ax.set_title("3. Stateless Continuous Multi-Hop Reasoning")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1, 0]
    vd = [bs[a]["voice_dir_prob"] for a in ARM_ORDER]
    vc = [bs[a]["voice_chain_prob"] for a in ARM_ORDER]
    ax.bar(x - 0.18, vd, 0.34, label="Throat Gate (Direct Obj)", color="#27ae60")
    ax.bar(x + 0.18, vc, 0.34, label="Throat Gate (Chained Obj)", color="#8e44ad")
    ax.axhline(0.5, ls="--", color="k", lw=1, label="Disinhibition Threshold (0.5)")
    for i, (v1, v2) in enumerate(zip(vd, vc)):
        ax.text(i - 0.18, v1 + 0.03, f"{v1:.2f}", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 0.03, f"{v2:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 1.22); ax.set_ylabel("Mean Throat-Release Prob")
    ax.set_title("4. Emergent Continuous Throat Gate (ZERO inner_thinking!)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1, 1]
    sc = [bs[a]["silent_ticks_chain"] for a in ARM_ORDER]
    sd = [bs[a]["silent_ticks_dir"] for a in ARM_ORDER]
    ax.bar(x - 0.18, sc, 0.34, label="Silent Rehearsal Ticks (Chained)", color="#8e44ad")
    ax.bar(x + 0.18, sd, 0.34, label="Silent Rehearsal Ticks (Direct)", color="#f39c12")
    for i, (v1, v2) in enumerate(zip(sc, sd)):
        ax.text(i - 0.18, v1 + 0.8, f"{v1:.1f}", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 0.8, f"{v2:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, max(30.0, max(max(sc), max(sd)) + 8.0)); ax.set_ylabel("Continuous Silent Ticks (20 ms)")
    ax.set_title("5. Continuous Silent Rehearsal Latency (No State Machine!)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1, 2]
    sil = [bs[a]["ood_silence"] * 100 for a in ARM_ORDER]
    sh  = [bs[a]["unseen_shadow_cos"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.18, sil, 0.34, label="Emergent OOD Silence (%)", color="#16a085")
    ax.bar(x + 0.18, sh,  0.34, label="Live 360/600ms Shadow (%)", color="#34495e")
    for i, (v1, v2) in enumerate(zip(sil, sh)):
        ax.text(i - 0.18, v1 + 2, f"{v1:.0f}%", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 2, f"{v2:.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 125); ax.set_ylabel("Score (%)")
    ax.set_title(f"6. OOD Silence & Live 360/600ms Shadow (Holm {summ['holm_significant']}/{summ['holm_total']})")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = FIG / "omni6_stateless_unified_field.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Saved {out_png}")


if __name__ == "__main__":
    main()
