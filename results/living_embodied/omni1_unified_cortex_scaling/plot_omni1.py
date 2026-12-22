#!/usr/bin/env python3
"""Six-panel scientific figure for Omni-1 Unified Homogeneous Multi-Sheet Sparse Cortex."""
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
    "A_Flat_D1_Baseline",
    "B_Hier_D2_NoInner",
    "C_Omni_D3_Narrow",
    "D_Omni_Unified_Scale",
]
SHORT = ["A: Flat D1\n(No Hier)", "B: Hier D2\n(No Inner)", "C: Omni D3\n(Narrow)", "D: Omni-1\n(Unified Scale)"]
COLORS = ["#7f8c8d", "#e67e22", "#2980b9", "#16a085"]


def main():
    with open(RES / "summary.json") as f:
        summ = json.load(f)
    bs = summ["blind_summary"]
    sc = summ["sparse_scale_256"]

    evo_by_arm = {}
    with open(RES / "evolution.csv") as f:
        for row in csv.DictReader(f):
            a = row["arm"]; g = int(row["gen"]); tf = float(row["top_fit"])
            evo_by_arm.setdefault(a, {}).setdefault(g, []).append(tf)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=150)
    fig.suptitle("Omni-1: Unified Homogeneous Multi-Sheet Sparse Cortex (448 B Omni-StreamDNA, Zero-Freeze)",
                 fontsize=13.5, fontweight="bold", y=0.98)

    # Panel 1: Evolution
    ax = axes[0, 0]
    for arm, col, lbl in zip(ARM_ORDER, COLORS, ["A (D1)", "B (D2)", "C (D3-Nar)", "D (Omni-1)"]):
        if arm in evo_by_arm:
            gs = sorted(evo_by_arm[arm].keys())
            ax.plot(gs, [np.mean(evo_by_arm[arm][g]) for g in gs], label=lbl, color=col, lw=2.2)
    ax.set_title("1. From-Scratch PGPE-ClipUp Evolution (mu=0.0)")
    ax.set_xlabel("Generation"); ax.set_ylabel("Top Fitness")
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9)

    # Panel 2: Unseen-Shift 2D RGB Vision -> Spoken 10-Muscle CV Identification
    ax = axes[0, 1]
    x = np.arange(4)
    id_f = [bs[a]["vis_id_acc"] * 100 for a in ARM_ORDER]
    id_o = [bs[a]["onset_id_acc"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.18, id_f, 0.34, label="Shifted 2D Full CV ID (%)", color="#2980b9")
    ax.bar(x + 0.18, id_o, 0.34, label="Shifted 2D Consonant-Onset ID (%)", color="#c0392b")
    for i, (vf, vo) in enumerate(zip(id_f, id_o)):
        ax.text(i - 0.18, vf + 2, f"{vf:.0f}%", ha="center", fontsize=8)
        ax.text(i + 0.18, vo + 2, f"{vo:.0f}%", ha="center", fontsize=8)
    ax.axhline(100.0 / 6.0, ls="--", color="gray", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 122); ax.set_ylabel("Accuracy (%)")
    ax.set_title("2. Unseen-Shift 2D RGB Vision -> Spoken CV")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel 3: Autonomous Multi-Hop Silent Reasoning (ZERO hop-count/silent switch!)
    ax = axes[0, 2]
    ca = [bs[a]["chain_acc"] * 100 for a in ARM_ORDER]
    cc = [bs[a]["chain_cos"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.18, ca, 0.34, label="Autonomous Chain Acc (%)", color="#16a085")
    ax.bar(x + 0.18, cc, 0.34, label="Spoken Answer 24-Mel (%)", color="#9b59b6")
    for i, (v1, v2) in enumerate(zip(ca, cc)):
        ax.text(i - 0.18, v1 + 2, f"{v1:.0f}%", ha="center", fontsize=8)
        ax.text(i + 0.18, v2 + 2, f"{v2:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 125); ax.set_ylabel("Score (%)")
    ax.set_title("3. Zero-Switch Autonomous Silent Reasoning (u=0)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel 4: Shifted 2D Acoustic Quality + Unseen CV Echo
    ax = axes[1, 0]
    w = 0.25
    vc = [bs[a]["vis_shift_cos"] for a in ARM_ORDER]
    oc = [bs[a]["vis_onset_cos"] for a in ARM_ORDER]
    ue = [bs[a]["unseen_echo_cos"] for a in ARM_ORDER]
    ax.bar(x - w, vc, w, label="Shifted Vis Full Cos", color="#2c3e50")
    ax.bar(x,     oc, w, label="Shifted Vis Onset Cos", color="#e74c3c")
    ax.bar(x + w, ue, w, label="Unseen CV Echo Cos", color="#16a085")
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 1.15); ax.set_ylabel("24-Mel Cosine")
    ax.set_title("4. Shifted-2D Articulation & Unseen CV Echo")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel 5: Zero-Retrain Cortical Width Scaling (W = 32 -> 256 -> 4,096) on 256 Concepts!
    ax = axes[1, 1]
    caps = ["32", "256", "4096"]
    mast = [sc[c]["mastered_256"] for c in caps]
    xx = np.arange(3)
    bars = ax.bar(xx, mast, 0.52, color=["#95a5a6", "#2980b9", "#16a085"])
    for i, m in enumerate(mast):
        ax.text(i, m + 5, f"{m:.1f}/256", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(xx); ax.set_xticklabels(["W = 32", "W = 256", "W = 4,096"], fontsize=9.5)
    ax.set_ylim(0, 275); ax.set_ylabel("Mastered Concepts / 256")
    ax.set_title("5. Zero-Retrain Width Scaling (Same 448 B DNA)")
    ax.grid(axis="y", alpha=0.25)

    # Panel 6: OOD Honest Silence + Paired Holm Summary
    ax = axes[1, 2]
    sil = [bs[a]["ood_silence"] * 100 for a in ARM_ORDER]
    ax.bar(x, sil, 0.50, color=COLORS)
    for i, s in enumerate(sil):
        ax.text(i, s + 2, f"{s:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 118); ax.set_ylabel("OOD Honest Silence (%)")
    ax.set_title(f"6. Unheard Shifted-2D OOD Silence (Holm {summ['holm_significant']}/{summ['holm_total']})")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = FIG / "omni1_unified_cortex_scaling.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Saved {out_png}")


if __name__ == "__main__":
    main()
