#!/usr/bin/env python3
"""Six-panel scientific figure for Omni-8 Fast-Slow Dual Thinking Brain."""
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

ARM_ORDER = ["A_FastOnly_NoSlowWM", "B_FastSlow_NoInnerVoice", "C_Omni8_FastSlow_Thinking"]
SHORT = ["A: Fast-Only\n(No Slow WM)", "B: Fast+Slow\n(No Inner Voice)", "C: Omni-8 Fast+Slow\nThinking (528 B)"]
COLORS = ["#e67e22", "#8e44ad", "#16a085"]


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
    fig.suptitle("Omni-8: Fast-Slow Dual Cortex Breaks Sparse 3.5s-5.0s Delayed Thinking Wall (Vision+Hearing+Speaking!)",
                 fontsize=12.4, fontweight="bold", y=0.98)

    ax = axes[0, 0]
    for arm, col, lbl in zip(ARM_ORDER, COLORS, ["A (Fast-Only)", "B (No Inner Voice)", "C (Omni-8 Dual)"]):
        if arm in evo_by_arm:
            gs = sorted(evo_by_arm[arm].keys())
            ax.plot(gs, [np.mean(evo_by_arm[arm][g]) for g in gs], label=lbl, color=col, lw=2.2)
    ax.axvline(45, ls="--", color="#8e44ad", lw=1.2, alpha=0.8, label="Gen 45 Awakening (mu=0)")
    ax.set_title("1. Zero-Prior Evolution (480k Lives on G4 Blackwell)")
    ax.set_xlabel("Generation"); ax.set_ylabel("Top Fitness")
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8.5)

    x = np.arange(3)
    ax = axes[0, 1]
    e_soc = [bs[a]["social_early_acc"] * 100 for a in ARM_ORDER]
    l_soc = [bs[a]["social_late_acc"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.18, e_soc, 0.34, label="Early Social Trials (0-3)", color="#95a5a6")
    ax.bar(x + 0.18, l_soc, 0.34, label="Late Social Trials (12-19)", color="#16a085")
    ax.axhline(50.0, ls="--", color="k", lw=1, label="Random Secret-Rule Chance (50%)")
    for i, (v1, v2) in enumerate(zip(e_soc, l_soc)):
        ax.text(i - 0.18, v1 + 2, f"{v1:.0f}%", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 2, f"{v2:.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 120); ax.set_ylabel("Accuracy (%)")
    ax.set_title("2. Within-Life Sparse Caregiver Smile (+1/-1) Learning")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=7.8, loc="upper left")

    ax = axes[0, 2]
    c2  = [bs[a]["cond_acc_2s"] * 100 for a in ARM_ORDER]
    c35 = [bs[a]["cond_acc_35s"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.18, c2,  0.34, label="Blind 2.0s Silence Delay (~3.5s Span)", color="#2980b9")
    ax.bar(x + 0.18, c35, 0.34, label="UNSEEN 3.5s Silence (~5.0s Span!)", color="#27ae60")
    ax.axhline(50.0, ls="--", color="k", lw=1, label="Random Chance (50%)")
    for i, (v1, v2) in enumerate(zip(c2, c35)):
        ax.text(i - 0.18, v1 + 2, f"{v1:.0f}%", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 2, f"{v2:.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 120); ax.set_ylabel("Blind Conditional Accuracy (%)")
    ax.set_title("3. Blind Goal-Conditioned Thinking & 3.5s Generalization")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=7.8, loc="upper left")

    ax = axes[1, 0]
    da = [bs[a]["cond_dir_acc"] * 100 for a in ARM_ORDER]
    ra = [bs[a]["cond_rea_acc"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.18, da, 0.34, label="System-1 Direct ('shi'/'di') Acc (%)", color="#f39c12")
    ax.bar(x + 0.18, ra, 0.34, label="System-2 Reasoned ('gu') Acc (%)", color="#8e44ad")
    for i, (v1, v2) in enumerate(zip(da, ra)):
        ax.text(i - 0.18, v1 + 2, f"{v1:.0f}%", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 2, f"{v2:.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 120); ax.set_ylabel("Accuracy (%)")
    ax.set_title("4. Same Visual Objects: System-1 vs System-2 Breakdown")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=7.8, loc="upper left")

    ax = axes[1, 1]
    hd = [bs[a]["hops_direct"] for a in ARM_ORDER]
    hr = [bs[a]["hops_reason"] for a in ARM_ORDER]
    ax.bar(x - 0.18, hd, 0.34, label="Silent Hops on Direct Cue", color="#f39c12")
    ax.bar(x + 0.18, hr, 0.34, label="Silent Hops on Reason Cue", color="#8e44ad")
    for i, (v1, v2) in enumerate(zip(hd, hr)):
        ax.text(i - 0.18, v1 + 0.05, f"{v1:.2f}", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 0.05, f"{v2:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, max(2.8, max(hr + hd) + 0.7)); ax.set_ylabel("Silent Hops (think_max_u = 0.0)")
    ax.set_title("5. Emergent Intent-Controlled Thinking Depth (Same Objects!)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1, 2]
    vid = [bs[a]["vis_id_acc"] * 100 for a in ARM_ORDER]
    ue  = [bs[a]["unseen_echo_cos"] * 100 for a in ARM_ORDER]
    sil = [bs[a]["ood_silence"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.24, vid, 0.22, label="Shifted 2D ID (%)", color="#2980b9")
    ax.bar(x + 0.00, ue,  0.22, label="360/600ms Echo (%)", color="#34495e")
    ax.bar(x + 0.24, sil, 0.22, label="OOD Silence (%)", color="#16a085")
    for i, (v1, v2, v3) in enumerate(zip(vid, ue, sil)):
        ax.text(i - 0.24, v1 + 2, f"{v1:.0f}", ha="center", fontsize=8)
        ax.text(i + 0.00, v2 + 2, f"{v2:.0f}", ha="center", fontsize=8)
        ax.text(i + 0.24, v3 + 2, f"{v3:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 125); ax.set_ylabel("Score (%)")
    ax.set_title(f"6. Preserved AV Skills (Holm {summ['holm_significant']}/{summ['holm_total']} sig)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=7.6, loc="upper left")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = FIG / "omni8_fastslow_thinking_brain.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Saved {out_png}")


if __name__ == "__main__":
    main()
