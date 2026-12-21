#!/usr/bin/env python3
"""Generate 6-panel publication figure for AV-2d Unified Grand-Champion AV-StreamDNA."""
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

def main():
    with open(RES / "summary.json") as f:
        summ = json.load(f)
    bs = summ["blind_summary"]

    evo = {}
    with open(RES / "evolution.csv") as f:
        for r in csv.DictReader(f):
            evo.setdefault(r["arm"], {}).setdefault(int(r["gen"]), []).append(float(r["unseen_combo"]))

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8), dpi=160)
    fig.suptitle("AV-2d: Dual-Pathway Compositional Cortex (Intelligence vs Rote) + Unified Embodied Skills + 8→128 Scaling Law (32 Blind Seeds FP64)",
                 fontsize=13.5, fontweight="bold", y=0.98)

    colors = {
        "A_NoATP_Holistic": "#6b7280",
        "B_ATP_Holistic":   "#f59e0b",
        "C_NoATP_Dual":     "#2563eb",
        "D_ATP_Dual":       "#059669",
    }
    labels = {
        "A_NoATP_Holistic": "A: NoATP + Holistic",
        "B_ATP_Holistic":   "B: +ATP + Holistic",
        "C_NoATP_Dual":     "C: NoATP + Dual-Cortex",
        "D_ATP_Dual":       "D: +ATP + Dual-Cortex (328 B)",
    }

    # Panel 1: Zero-Shot Unseen Compositional Intelligence Over Evolution
    ax = axes[0, 0]
    for arm in colors:
        gens = sorted(evo[arm].keys())
        vals = [np.mean(evo[arm][g]) for g in gens]
        ax.plot(gens, vals, lw=2.2, color=colors[arm], label=labels[arm])
    ax.axhline(0.63, color="#dc2626", ls="--", lw=1.3, label="Holistic Neighbor Ceiling (~0.63)")
    ax.set_title("1. Breaking the 0.63 Rote Ceiling Over Evolution", fontweight="bold")
    ax.set_xlabel("Generation"); ax.set_ylabel("4 Held-Out UNSEEN Combos Match")
    ax.set_ylim(0, 1.02); ax.grid(alpha=0.25); ax.legend(fontsize=8.2, loc="lower right")

    # Panel 2: 2x2 Compositional Generalization, Anti-Overwrite & >1 OOD Silence
    ax = axes[0, 1]
    arm_list = ["A_NoATP_Holistic", "B_ATP_Holistic", "C_NoATP_Dual", "D_ATP_Dual"]
    x = np.arange(4); w = 0.25
    b1 = [bs[a]["seen_b1_retain"] for a in arm_list]
    uc = [bs[a]["unseen_combo"] for a in arm_list]
    os_ = [bs[a]["ood_silence"] for a in arm_list]
    ax.bar(x - w, b1, w, color="#10b981", label="Block-1 Anti-Overwrite")
    ax.bar(x,     uc, w, color="#2563eb", label="4 UNSEEN Combos (Zero-Shot!)")
    ax.bar(x + w, os_, w, color="#8b5cf6", label=">1 OOD Silence Rate")
    for i in range(4):
        ax.text(x[i], uc[i] + 0.02, f"{uc[i]:.2f}", ha="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")
        ax.text(x[i] + w, os_[i] + 0.02, f"{os_[i]*100:.0f}%", ha="center", fontsize=8, color="#5b21b6")
    ax.set_xticks(x); ax.set_xticklabels(["A\nNoATP\nHolistic", "B\n+ATP\nHolistic", "C\nNoATP\nDual", "D\n+ATP\nDual"], fontsize=8.8)
    ax.set_ylim(0, 1.15); ax.set_title("2. Compositional Intelligence vs >1 Anti-Hallucination", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.2, loc="upper left")

    # Panel 3: Unified Grand-Champion Embodied Skills (D_ATP_Dual 328 B)
    ax = axes[0, 2]
    d = bs["D_ATP_Dual"]
    d16 = bs["D_Scale_Cap16"]
    sk_names = ["Active\nGaze", "Social\nSmile", "Dream\nBefore", "Dream\nAfter", "Injury\nBefore", "Injury\nAfter", "2-Agent\nDialogue"]
    sk_vals  = [d["gaze_acuity"], d["social_match"], d["dream_before"], d["dream_after"],
                d["injury_before"], d["injury_after"], d16["dialogue_acc"]]
    sk_cols  = ["#0ea5e9", "#f59e0b", "#9ca3af", "#059669", "#9ca3af", "#10b981", "#7c3aed"]
    xs = np.arange(len(sk_names))
    ax.bar(xs, sk_vals, color=sk_cols, width=0.62)
    for i, v in enumerate(sk_vals):
        ax.text(xs[i], v + 0.025, f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(sk_names, fontsize=8.3)
    ax.set_ylim(0, 1.15); ax.set_title("3. Unified Embodied Skills in ONE 328 B DNA (Arm D)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Extreme Scaling Up 8 -> 16 -> 32 -> 64 -> 128 on 64-Concept Lifelong Stream
    caps = [8, 16, 32, 64, 128]
    cx = np.arange(len(caps))
    ax = axes[1, 0]
    d_m64 = [bs[f"D_Scale_Cap{c}"]["life64_mastered"] for c in caps]
    b_m64 = [bs[f"B_Scale_Cap{c}"]["life64_mastered"] for c in caps]
    ax.plot(cx, d_m64, "-o", lw=2.6, ms=7, color="#059669", label="D (328 B ATP+Dual)")
    ax.plot(cx, b_m64, "--s", lw=2.2, ms=6.5, color="#f59e0b", label="B (316 B ATP+Holistic)")
    for i in range(len(caps)):
        ax.text(cx[i], d_m64[i] + 2.0, f"{d_m64[i]:.1f}/64", ha="center", fontsize=8.5, fontweight="bold", color="#065f46")
        ax.text(cx[i], b_m64[i] - 4.2, f"{b_m64[i]:.1f}", ha="center", fontsize=8, color="#b45309")
    ax.set_xticks(cx); ax.set_xticklabels([str(c) for c in caps])
    ax.set_ylim(0, 68); ax.set_xlabel("Microcolumn Capacity (SAME Frozen DNA!)")
    ax.set_ylabel("Mastered Concepts (out of 64)")
    ax.set_title("4. Extreme Scaling Up 8→128: 64-Concept Lifelong Memory", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.5, loc="upper left")

    # Panel 5: Large-Scale Anti-Forgetting (Early-16 Retention After 48 More Concepts)
    ax = axes[1, 1]
    d_e16 = [bs[f"D_Scale_Cap{c}"]["life64_early16"] for c in caps]
    b_e16 = [bs[f"B_Scale_Cap{c}"]["life64_early16"] for c in caps]
    d_col = [bs[f"D_Scale_Cap{c}"]["life64_cols"] for c in caps]
    ax.plot(cx, d_e16, "-o", lw=2.6, ms=7, color="#059669", label="D Early-16 Retention")
    ax.plot(cx, b_e16, "--s", lw=2.2, ms=6.5, color="#f59e0b", label="B Early-16 Retention")
    for i in range(len(caps)):
        ax.text(cx[i], d_e16[i] + 0.035, f"{d_e16[i]:.2f}\n({d_col[i]:.0f}c)", ha="center", fontsize=7.8, color="#065f46")
    ax.set_xticks(cx); ax.set_xticklabels([str(c) for c in caps])
    ax.set_ylim(0, 1.05); ax.set_xlabel("Microcolumn Capacity (SAME Frozen DNA!)")
    ax.set_ylabel("Early-16 Match After 48 New Concepts")
    ax.set_title("5. Scaling Up 8→128: Large-Scale Anti-Forgetting", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.5, loc="lower right")

    # Panel 6: 6x6 = 36 Compositional Grid (12 HELD-OUT UNSEEN Combos!)
    ax = axes[1, 2]
    d_6s = [bs[f"D_Scale_Cap{c}"]["grid6x6_seen"] for c in caps]
    d_6u = [bs[f"D_Scale_Cap{c}"]["grid6x6_unseen"] for c in caps]
    b_6u = [bs[f"B_Scale_Cap{c}"]["grid6x6_unseen"] for c in caps]
    ax.plot(cx, d_6u, "-o", lw=2.6, ms=7, color="#2563eb", label="D (Dual) 6×6 UNSEEN (12 combos!)")
    ax.plot(cx, d_6s, ":^", lw=2.0, ms=6, color="#059669", label="D (Dual) 6×6 Seen (24 combos)")
    ax.plot(cx, b_6u, "--s", lw=2.2, ms=6.5, color="#f59e0b", label="B (Holistic) 6×6 UNSEEN")
    for i in range(len(caps)):
        ax.text(cx[i], d_6u[i] + 0.03, f"{d_6u[i]:.2f}", ha="center", fontsize=8.5, fontweight="bold", color="#1d4ed8")
        ax.text(cx[i], b_6u[i] - 0.06, f"{b_6u[i]:.2f}", ha="center", fontsize=8, color="#b45309")
    ax.set_xticks(cx); ax.set_xticklabels([str(c) for c in caps])
    ax.set_ylim(0, 1.05); ax.set_xlabel("Microcolumn Capacity (SAME Frozen DNA!)")
    ax.set_ylabel("Spectral Match")
    ax.set_title("6. Scaling 6×6 Grid: Dual-Cortex vs Holistic UNSEEN", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.2, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = FIG / "av2d_unified_grand_streamdna.png"
    plt.savefig(out_p, dpi=160)
    print(f"[PLOT] Saved {out_p}", flush=True)

if __name__ == "__main__":
    main()
