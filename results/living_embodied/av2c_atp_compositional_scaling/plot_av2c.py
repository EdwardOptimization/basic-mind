import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    wd = Path(__file__).resolve().parent
    with open(wd / "results" / "summary.json") as f: summ = json.load(f)
    with open(wd / "results" / "evolution.csv") as f: evo = list(csv.DictReader(f))
    bs = summ["blind_summary"]

    arms4 = ["A_NoATP_Iso", "B_ATP_Iso", "C_NoATP_Subspace", "D_ATP_Subspace"]
    lbl4 = ["A: NoATP\nIsotropic", "B: +ATP\nIsotropic", "C: NoATP\nSubspace β_kj", "D: +ATP\nSubspace β_kj"]
    col4 = ["#6b7280", "#f59e0b", "#2563eb", "#059669"]

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10), dpi=180)
    fig.patch.set_facecolor("white")

    # 1. Evolution curve (unseen compositional generalization over 100 gens)
    ax = axes[0, 0]
    for a, l, c in zip(arms4, ["A NoATP+Iso", "B +ATP+Iso", "C NoATP+Subspace", "D +ATP+Subspace"], col4):
        gs = sorted(set(int(r["gen"]) for r in evo if r["arm"] == a))
        ys = [np.mean([float(r["unseen_combo"]) for r in evo if r["arm"] == a and int(r["gen"]) == g]) for g in gs]
        ax.plot(gs, ys, label=l, color=c, lw=2.2)
    ax.set_title("1. Zero-Shot Compositional Intelligence Over Evolution", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Generation"); ax.set_ylabel("4 Held-Out Unseen Combos Match"); ax.grid(alpha=0.25); ax.legend(fontsize=8)

    # 2. Seen Anti-Overwrite Retention vs Zero-Shot Unseen Compositional Generalization (Intelligence vs Rote!)
    ax = axes[0, 1]
    x = np.arange(4)
    ax.bar(x - 0.25, [bs[a]["seen_b1_retain"] for a in arms4], 0.24, label="Block-1 Retain (Anti-Overwrite)", color="#059669")
    ax.bar(x,        [bs[a]["seen_b2_match"] for a in arms4],  0.24, label="Block-2 Seen", color="#94a3b8")
    ax.bar(x + 0.25, [bs[a]["unseen_combo"] for a in arms4],   0.24, label="4 UNSEEN Combos (Zero-Shot!)", color="#2563eb")
    for i, a in enumerate(arms4):
        ax.text(x[i] + 0.25, bs[a]["unseen_combo"] + 0.02, f"{bs[a]['unseen_combo']:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    ax.set_xticks(x); ax.set_xticklabels(lbl4, fontsize=8); ax.set_ylim(0, 1.12)
    ax.set_title("2. Anti-Overwrite & Compositional Generalization (4x4)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5)

    # 3. Runtime ATP Metabolic Cost & Beta Anisotropy (Subspace Factorization Signature)
    ax = axes[0, 2]
    ax.bar(x - 0.18, [bs[a]["mean_atp"] for a in arms4], 0.34, label="Total Runtime ATP ↓", color="#ef4444")
    ax.bar(x + 0.18, [bs[a]["beta_aniso"] for a in arms4], 0.34, label="β_kj Anisotropy (Subspace)", color="#7c3aed")
    for i, a in enumerate(arms4):
        ax.text(x[i] - 0.18, bs[a]["mean_atp"] + 0.02, f"{bs[a]['mean_atp']:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + 0.18, bs[a]["beta_aniso"] + 0.02, f"{bs[a]['beta_aniso']:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(lbl4, fontsize=8)
    ax.set_title("3. Metabolic ATP Thrift & Subspace Specialization", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

    # 4. CONTINUOUS SCALING UP (cap = 8 -> 16 -> 32 -> 64): 36-Concept Lifelong Mastered Count!
    ax = axes[1, 0]
    caps = [8, 16, 32, 64]
    d_m36 = [bs[f"D_Scale_Cap{c}"]["life36_mastered"] for c in caps]
    b_m36 = [bs[f"B_Scale_Cap{c}"]["life36_mastered"] for c in caps]
    ax.plot(caps, d_m36, "o-", color="#059669", lw=2.6, ms=8, label="D (304 B ATP+Subspace)")
    ax.plot(caps, b_m36, "s--", color="#f59e0b", lw=2.2, ms=7, label="B (296 B ATP+Isotropic)")
    for c, vd, vb in zip(caps, d_m36, b_m36):
        ax.text(c, vd + 1.0, f"{vd:.1f}/36", ha="center", fontsize=8.5, fontweight="bold", color="#065f46")
        ax.text(c, vb - 2.2, f"{vb:.1f}", ha="center", fontsize=8, color="#b45309")
    ax.set_xscale("log", base=2); ax.set_xticks(caps); ax.set_xticklabels([str(c) for c in caps])
    ax.set_ylim(0, 39); ax.set_xlabel("Microcolumn Capacity (Same Frozen <304 B DNA!)")
    ax.set_ylabel("Mastered Concepts (out of 36)")
    ax.set_title("4. Scaling Up 8→64: 36-Concept Lifelong Memory", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    # 5. CONTINUOUS SCALING UP: Early-12 Concept Zero-Forgetting Retention After 24 More Concepts!
    ax = axes[1, 1]
    d_e12 = [bs[f"D_Scale_Cap{c}"]["life36_early12"] for c in caps]
    b_e12 = [bs[f"B_Scale_Cap{c}"]["life36_early12"] for c in caps]
    d_cols = [bs[f"D_Scale_Cap{c}"]["life36_cols"] for c in caps]
    ax.plot(caps, d_e12, "o-", color="#059669", lw=2.6, ms=8, label="D Early-12 Retention")
    ax.plot(caps, b_e12, "s--", color="#f59e0b", lw=2.2, ms=7, label="B Early-12 Retention")
    for c, vd, cl in zip(caps, d_e12, d_cols):
        ax.text(c, vd + 0.03, f"{vd:.2f}\n({cl:.0f}c)", ha="center", fontsize=8, color="#065f46")
    ax.set_xscale("log", base=2); ax.set_xticks(caps); ax.set_xticklabels([str(c) for c in caps])
    ax.set_ylim(0, 1.05); ax.set_xlabel("Microcolumn Capacity (Same DNA)")
    ax.set_ylabel("Early-12 Match After 24 More Concepts")
    ax.set_title("5. Scaling Up 8→64: Large-Scale Anti-Forgetting", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    # 6. CONTINUOUS SCALING UP: 6x6 = 36 Compositional Grid (12 Held-Out Zero-Shot Unseen Combos!)
    ax = axes[1, 2]
    d_g6u = [bs[f"D_Scale_Cap{c}"]["grid6x6_unseen"] for c in caps]
    b_g6u = [bs[f"B_Scale_Cap{c}"]["grid6x6_unseen"] for c in caps]
    d_g6s = [bs[f"D_Scale_Cap{c}"]["grid6x6_seen"] for c in caps]
    ax.plot(caps, d_g6u, "o-", color="#2563eb", lw=2.6, ms=8, label="D 6x6 UNSEEN (12 combos)")
    ax.plot(caps, d_g6s, "^:", color="#059669", lw=2.0, ms=7, label="D 6x6 Seen (24 combos)")
    ax.plot(caps, b_g6u, "s--", color="#f59e0b", lw=2.2, ms=7, label="B (Iso) 6x6 UNSEEN")
    for c, vd in zip(caps, d_g6u):
        ax.text(c, vd + 0.03, f"{vd:.2f}", ha="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    ax.set_xscale("log", base=2); ax.set_xticks(caps); ax.set_xticklabels([str(c) for c in caps])
    ax.set_ylim(0, 1.05); ax.set_xlabel("Microcolumn Capacity (Same DNA)")
    ax.set_ylabel("Spectral Match")
    ax.set_title("6. Scaling Up 8→64: 6x6 Compositional Generalization", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=7.5)

    fig.suptitle("AV-2c: Metabolic ATP + Subspace Factorization (Intelligence vs Rote) + 8→16→32→64 Scaling Law (32 Blind Seeds FP64)",
                 fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = wd / "figures" / "av2c_atp_compositional_scaling.png"
    plt.savefig(out, dpi=180)
    print("Saved figure:", out, flush=True)

if __name__ == "__main__":
    main()
