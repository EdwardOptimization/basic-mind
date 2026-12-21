#!/usr/bin/env python3
"""Generate 6-panel publication figure for AV-5 Autonomous Self-Learner & Sparse 16->4,096 Scaling."""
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
            evo.setdefault(r["arm"], {}).setdefault(int(r["gen"]), []).append(float(r["lib24_mastered"]))

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8), dpi=160)
    fig.suptitle("AV-5 Autonomous Self-Learner: ρ-Driven Epistemic Curiosity + Sparse Cortex Scaling (cap = 16 → 4,096, 512-Concept Lifelong Stream)",
                 fontsize=13, fontweight="bold", y=0.98)

    colors = {"A_Passive_Random": "#6b7280", "B_Active_Curiosity": "#2563eb", "C_Autonomous_SelfLearner": "#059669"}
    labels = {
        "A_Passive_Random": "A: Passive Random (296 B)",
        "B_Active_Curiosity": "B: Active ρ-Curiosity (316 B)",
        "C_Autonomous_SelfLearner": "C: Autonomous Curiosity + Self-Study (328 B)",
    }

    # 1. Evolution of Mastered Concepts Under Tight 36-Query Budget
    ax = axes[0, 0]
    for arm in colors:
        gens = sorted(evo[arm].keys())
        ax.plot(gens, [np.mean(evo[arm][g]) for g in gens], lw=2.3, color=colors[arm], label=labels[arm])
    ax.set_title("1. Self-Directed Mastery (24-Concept Library, 36 Queries)", fontweight="bold")
    ax.set_xlabel("Generation"); ax.set_ylabel("Mastered Concepts (/24)")
    ax.set_ylim(0, 25); ax.grid(alpha=0.25); ax.legend(fontsize=8.2, loc="lower right")

    # 2. Blind 24-Concept Open Library: Mastered & Unique Coverage
    ax = axes[0, 1]
    arms = ["A_Passive_Random", "B_Active_Curiosity", "C_Autonomous_SelfLearner"]
    x = np.arange(3); w = 0.32
    m24 = [bs[a]["lib24_mastered"] for a in arms]
    u24 = [bs[a]["lib24_unique"] for a in arms]
    ax.bar(x - w/2, u24, w, color="#3b82f6", label="Unique Concepts Self-Queried (/24)")
    ax.bar(x + w/2, m24, w, color="#059669", label="Mastered Concepts (/24)")
    for i in range(3):
        ax.text(x[i] - w/2, u24[i] + 0.5, f"{u24[i]:.1f}", ha="center", fontsize=8.8, color="#1d4ed8")
        ax.text(x[i] + w/2, m24[i] + 0.5, f"{m24[i]:.1f}", ha="center", fontsize=9, fontweight="bold", color="#065f46")
    ax.set_xticks(x); ax.set_xticklabels(["A\nPassive\nRandom", "B\nActive\nCuriosity", "C\nAutonomous\n+Self-Study"], fontsize=8.8)
    ax.set_ylim(0, 27); ax.set_title("2. Active ρ-Curiosity vs Passive Random (32 Blind Seeds)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.2)

    # 3. Scaled 128-Concept Open Autonomous Library (180 Queries, cap=1024)
    ax = axes[0, 2]
    xc = np.arange(2)
    c128_m = bs["C_Scale_Cap1024"]["lib128_mastered"]
    a128_m = bs["A_Scale_Cap1024"]["lib128_mastered"]
    c128_u = bs["C_Scale_Cap1024"]["lib128_unique"]
    a128_u = bs["A_Scale_Cap1024"]["lib128_unique"]
    ax.bar(xc - 0.18, [a128_u, c128_u], 0.34, color="#3b82f6", label="Unique Queried (/128)")
    ax.bar(xc + 0.18, [a128_m, c128_m], 0.34, color="#059669", label="Mastered (/128)")
    for i, (u, m) in enumerate([(a128_u, a128_m), (c128_u, c128_m)]):
        ax.text(i - 0.18, u + 2, f"{u:.1f}", ha="center", fontsize=9, color="#1d4ed8")
        ax.text(i + 0.18, m + 2, f"{m:.1f}", ha="center", fontsize=9.5, fontweight="bold", color="#065f46")
    ax.set_xticks(xc); ax.set_xticklabels(["Passive Random\n(296 B, cap=1024)", "Autonomous Self-Learner\n(328 B, cap=1024)"], fontsize=9)
    ax.set_ylim(0, 140); ax.set_title("3. Zero-Shot 128-Concept Open Library Self-Learning", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.2)

    # 4. EXTREME SPARSE SCALING LAW: cap = 16 -> 64 -> 256 -> 1024 -> 4096 on 512 Concepts!
    caps = [16, 64, 256, 1024, 4096]
    cx = np.arange(len(caps))
    ax = axes[1, 0]
    cm = [bs[f"C_Scale_Cap{c}"]["life512_mastered"] for c in caps]
    am = [bs[f"A_Scale_Cap{c}"]["life512_mastered"] for c in caps]
    ax.plot(cx, cm, "-o", lw=2.6, ms=7, color="#059669", label="C (Autonomous, 328 B)")
    ax.plot(cx, am, "--s", lw=2.2, ms=6.5, color="#6b7280", label="A (Passive, 296 B)")
    for i in range(len(caps)):
        ax.text(cx[i], cm[i] + 15, f"{cm[i]:.0f}/512", ha="center", fontsize=8.5, fontweight="bold", color="#065f46")
    ax.set_xticks(cx); ax.set_xticklabels([str(c) for c in caps])
    ax.set_ylim(0, 540); ax.set_xlabel("Sparse Cortical Capacity (SAME Frozen 328 B DNA!)")
    ax.set_ylabel("Mastered Concepts (out of 512!)")
    ax.set_title("4. Extreme 256× Scaling Up (16→4,096): 512-Concept Lifelong", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.5, loc="upper left")

    # 5. Early-64 Retention After Learning 448 More Concepts!
    ax = axes[1, 1]
    ce = [bs[f"C_Scale_Cap{c}"]["life512_early64"] for c in caps]
    ae = [bs[f"A_Scale_Cap{c}"]["life512_early64"] for c in caps]
    cc = [bs[f"C_Scale_Cap{c}"]["life512_cols"] for c in caps]
    ax.plot(cx, ce, "-o", lw=2.6, ms=7, color="#059669", label="C Early-64 Retention")
    ax.plot(cx, ae, "--s", lw=2.2, ms=6.5, color="#6b7280", label="A Early-64 Retention")
    for i in range(len(caps)):
        ax.text(cx[i], ce[i] + 0.035, f"{ce[i]:.2f}\n({cc[i]:.0f}c)", ha="center", fontsize=7.8, color="#065f46")
    ax.set_xticks(cx); ax.set_xticklabels([str(c) for c in caps])
    ax.set_ylim(0, 1.08); ax.set_xlabel("Sparse Cortical Capacity (SAME Frozen 328 B DNA!)")
    ax.set_ylabel("Early-64 Match After 448 New Concepts")
    ax.set_title("5. Massive Anti-Forgetting Across 512 Sequential Concepts", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.5, loc="lower right")

    # 6. Sparse Cortical O(1) Latency & OOD Silence Summary
    ax = axes[1, 2]
    with open(RES / "audit.json") as f:
        aud = json.load(f)["math"]
    p99s = [aud[a]["p99_cap4096_ms"] for a in arms]
    sils = [bs[a]["ood_silence"] for a in arms]
    ax.bar(x - 0.18, sils, 0.34, color="#8b5cf6", label=">1 OOD Silence Rate")
    ax2 = ax.twinx()
    ax2.bar(x + 0.18, p99s, 0.34, color="#f59e0b", label="cap=4096 p99 (ms)")
    for i in range(3):
        ax.text(x[i] - 0.18, sils[i] + 0.03, f"{sils[i]*100:.0f}%", ha="center", fontsize=8.5, color="#5b21b6")
        ax2.text(x[i] + 0.18, p99s[i] + 0.002, f"{p99s[i]:.3f}ms", ha="center", fontsize=8.5, fontweight="bold", color="#b45309")
    ax.set_xticks(x); ax.set_xticklabels(["A\nPassive", "B\nCuriosity", "C\nAutonomous"], fontsize=8.8)
    ax.set_ylim(0, 1.15); ax2.set_ylim(0, max(p99s) * 1.45 + 0.01)
    ax.set_ylabel(">1 OOD Silence Rate"); ax2.set_ylabel("cap=4,096 Single-Tick p99 (ms)")
    ax.set_title("6. O(1) Sparse Cortex Speed at cap=4,096 & >1 Silence", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = FIG / "av5_autonomous_curiosity_sparse_scaling.png"
    plt.savefig(out_p, dpi=160)
    print(f"[PLOT] Saved {out_p}", flush=True)

if __name__ == "__main__":
    main()
