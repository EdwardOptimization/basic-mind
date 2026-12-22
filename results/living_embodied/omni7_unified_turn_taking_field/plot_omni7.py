#!/usr/bin/env python3
"""Six-panel scientific figure for Omni-7 Physical Echoic Persistence + Emergent Turn-Taking & Silent Multi-Hop Field."""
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

ARM_ORDER = ["A_Flat_EmergentTurn", "B_EmergentTurn_NoLoop", "C_Omni7_Full_Emergent"]
SHORT = ["A: Flat +\nEmergent Turn", "B: Emergent Turn\nNo Loop", "C: Omni-7 Full\nEmergent (472 B)"]
COLORS = ["#7f8c8d", "#2980b9", "#16a085"]


def main():
    with open(RES / "summary.json") as f:
        summ = json.load(f)
    bs = summ["blind_summary"]
    ch_info = summ["champions"]

    evo_by_arm = {}
    with open(RES / "evolution.csv") as f:
        for row in csv.DictReader(f):
            a = row["arm"]; g = int(row["gen"]); tf = float(row["top_fit"])
            evo_by_arm.setdefault(a, {}).setdefault(g, []).append(tf)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=150)
    fig.suptitle("Omni-7: Physical 600ms Echoic Line + Emergent Turn-Taking & Silent Multi-Hop Field (0/10 State-Machine Tokens!)",
                 fontsize=12.4, fontweight="bold", y=0.98)

    ax = axes[0, 0]
    for arm, col, lbl in zip(ARM_ORDER, COLORS, ["A (Flat)", "B (No Loop)", "C (Omni-7)"]):
        if arm in evo_by_arm:
            gs = sorted(evo_by_arm[arm].keys())
            ax.plot(gs, [np.mean(evo_by_arm[arm][g]) for g in gs], label=lbl, color=col, lw=2.2)
    ax.axvline(45, ls="--", color="#8e44ad", lw=1.2, alpha=0.8, label="Gen 45 Loop Awakening (mu=0)")
    ax.set_title("1. Zero-Prior Evolution (w_listen & w_loop from mu=0)")
    ax.set_xlabel("Generation"); ax.set_ylabel("Top Fitness")
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8.5)

    ax = axes[0, 1]
    x = np.arange(3)
    tl = [bs[a]["turn_listen_prob"] for a in ARM_ORDER]
    te = [bs[a]["turn_echo_prob"] for a in ARM_ORDER]
    ax.bar(x - 0.18, tl, 0.34, label="Throat Prob While Caregiver Speaks", color="#e74c3c")
    ax.bar(x + 0.18, te, 0.34, label="Throat Prob On Physical Echo Wave", color="#27ae60")
    ax.axhline(0.5, ls="--", color="k", lw=1, label="Threshold (0.5)")
    for i, (v1, v2) in enumerate(zip(tl, te)):
        ax.text(i - 0.18, v1 + 0.03, f"{v1:.2f}", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 0.03, f"{v2:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 1.24); ax.set_ylabel("Mean Turn-Taking Gate Probability")
    ax.set_title("2. Microscope: Emergent Turn-Taking (NO State Machine!)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=7.8, loc="upper left")

    ax = axes[0, 2]
    id_f = [bs[a]["vis_id_acc"] * 100 for a in ARM_ORDER]
    ca = [bs[a]["chain_acc"] * 100 for a in ARM_ORDER]
    cc = [bs[a]["chain_cos"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.24, id_f, 0.22, label="Shifted 2D ID (%)", color="#2980b9")
    ax.bar(x + 0.00, ca,   0.22, label="Autonomous Chain Acc (%)", color="#16a085")
    ax.bar(x + 0.24, cc,   0.22, label="Chain Spoken Cos (%)", color="#9b59b6")
    for i, (v1, v2, v3) in enumerate(zip(id_f, ca, cc)):
        ax.text(i - 0.24, v1 + 2, f"{v1:.0f}", ha="center", fontsize=8)
        ax.text(i + 0.00, v2 + 2, f"{v2:.0f}", ha="center", fontsize=8)
        ax.text(i + 0.24, v3 + 2, f"{v3:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 125); ax.set_ylabel("Score (%)")
    ax.set_title("3. Vision ID & Multi-Hop Reasoning (Zero State Machines)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=7.8, loc="upper left")

    ax = axes[1, 0]
    lc = [bs[a]["loop_chain_prob"] for a in ARM_ORDER]
    ld = [bs[a]["loop_dir_prob"] for a in ARM_ORDER]
    ax.bar(x - 0.18, lc, 0.34, label="Silent-Loop Gate (Chained Obj)", color="#8e44ad")
    ax.bar(x + 0.18, ld, 0.34, label="Silent-Loop Gate (Direct Obj)", color="#f39c12")
    ax.axhline(0.5, ls="--", color="k", lw=1, label="Threshold (0.5)")
    for i, (v1, v2) in enumerate(zip(lc, ld)):
        ax.text(i - 0.18, v1 + 0.03, f"{v1:.2f}", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 0.03, f"{v2:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 1.24); ax.set_ylabel("Mean Silent-Loop Probability")
    ax.set_title("4. Microscope: Emergent Silent-Loop Gate (w_loop from mu=0)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1, 1]
    ch = [bs[a]["chain_hops"] for a in ARM_ORDER]
    dh = [bs[a]["direct_hops"] for a in ARM_ORDER]
    ax.bar(x - 0.18, ch, 0.34, label="Silent Rehearsal Cycles (Chained)", color="#8e44ad")
    ax.bar(x + 0.18, dh, 0.34, label="Silent Rehearsal Cycles (Direct)", color="#f39c12")
    for i, (v1, v2) in enumerate(zip(ch, dh)):
        ax.text(i - 0.18, v1 + 0.05, f"{v1:.2f}", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 0.05, f"{v2:.2f}", ha="center", fontsize=8.5)
    t_c = ch_info["C_Omni7_Full_Emergent"]["evolved_cycle_ticks"]
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, max(2.6, max(ch) + 0.7)); ax.set_ylabel("Silent Cycles (think_max_u = 0.0)")
    ax.set_title(f"5. Adaptive Silent Depth (Evolved Tempo T~{t_c:.1f} ticks)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1, 2]
    sil = [bs[a]["ood_silence"] * 100 for a in ARM_ORDER]
    ue  = [bs[a]["unseen_echo_cos"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.18, sil, 0.34, label="Zero-Switch OOD Silence (%)", color="#16a085")
    ax.bar(x + 0.18, ue,  0.34, label="360/600ms Variable-Tempo Echo (%)", color="#34495e")
    for i, (v1, v2) in enumerate(zip(sil, ue)):
        ax.text(i - 0.18, v1 + 2, f"{v1:.0f}%", ha="center", fontsize=8.5)
        ax.text(i + 0.18, v2 + 2, f"{v2:.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 125); ax.set_ylabel("Score (%)")
    ax.set_title(f"6. OOD Silence & 360/600ms Echo (Holm {summ['holm_significant']}/{summ['holm_total']})")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = FIG / "omni7_unified_turn_taking_field.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Saved {out_png}")


if __name__ == "__main__":
    main()
