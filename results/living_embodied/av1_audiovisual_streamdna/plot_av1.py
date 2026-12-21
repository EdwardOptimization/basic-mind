import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    work_dir = Path(__file__).resolve().parent
    with open(work_dir / "results" / "summary.json") as f:
        summ = json.load(f)
    with open(work_dir / "results" / "evolution.csv") as f:
        evo = list(csv.DictReader(f))
    with open(work_dir / "results" / "blind_per_seed.csv") as f:
        blind = list(csv.DictReader(f))

    arms4 = ["A_Soft_Fix8", "B_Soft_GrowMyelin", "C_DivEps0_Fix8", "D_DivEps0_GrowMyelin"]
    short4 = ["A: Softmax\nFixed-8", "B: Softmax\nGrow+Myelin", "C: No-Softmax\nFixed-8", "D: No-Softmax\nGrow+Myelin"]
    colors4 = ["#6b7280", "#f59e0b", "#2563eb", "#059669"]

    fig, axes = plt.subplots(2, 3, figsize=(17, 10), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel 1: Evolution curve (mean fitness over 100 gens)
    ax = axes[0, 0]
    for a, lbl, col in zip(arms4, ["A Soft+Fix8", "B Soft+Grow", "C DivEps0+Fix8", "D DivEps0+Grow"], colors4):
        gens = sorted(set(int(r["gen"]) for r in evo if r["arm"] == a))
        ys = [np.mean([float(r["mean_fit"]) for r in evo if r["arm"] == a and int(r["gen"]) == g]) for g in gens]
        ax.plot(gens, ys, label=lbl, color=col, lw=2.2)
    ax.set_title("1. Colab L4 Evolution (819,200 Lives)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Mean Multiplicative Fitness")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 2: Mastered Naming vs Unseen Anti-Hallucination Silence (32 blind seeds)
    ax = axes[0, 1]
    x = np.arange(4)
    w = 0.35
    m_vals = [summ["blind_summary"][a]["mastered_match"] for a in arms4]
    s_vals = [summ["blind_summary"][a]["unseen_silence_rate"] for a in arms4]
    b1 = ax.bar(x - w/2, m_vals, w, label="Mastered [0, rho] Match", color="#2563eb")
    b2 = ax.bar(x + w/2, s_vals, w, label="Unseen (>1) Silence Rate", color="#059669")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(short4, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_title("2. Naming vs Anti-Hallucination (32 Blind Seeds)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 3: Native 3-Zone Geometric Separation (total_act & weighted_mastery + AUROC)
    ax = axes[0, 2]
    bs_d = summ["blind_summary"]["D_DivEps0_GrowMyelin"]
    bs_a = summ["blind_summary"]["A_Soft_Fix8"]
    cats = ["[0, rho]\nMastered", "[rho, 1]\nUncertain", "> 1\nUnseen"]
    xc = np.arange(3)
    ax.bar(xc - 0.25, [bs_a["act_mastered"], bs_a["act_uncertain"], bs_a["act_unseen"]], 0.22,
           label="A (Softmax) sum(p_k)", color="#9ca3af")
    ax.bar(xc, [bs_d["act_mastered"], bs_d["act_uncertain"], bs_d["act_unseen"]], 0.22,
           label="D (No-Softmax) sum(p_k)", color="#2563eb")
    ax.bar(xc + 0.25, [bs_d["rho_mastered"], bs_d["rho_uncertain"], bs_d["rho_unseen"]], 0.22,
           label="D weighted mastery", color="#059669")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.set_title(f"3. Native 3-Zone Geometry (D AUROC: >1={bs_d['auroc_unseen_act']:.2f}, unc={bs_d['auroc_uncert_rho']:.2f})",
                 fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5)

    # Panel 4: Zero-Shot Phase 4 Continual Learning (Zero-Forgetting Retention vs New Acquisition)
    ax = axes[1, 0]
    p3_v = [summ["blind_summary"][a]["mastered_match"] for a in arms4]
    ret_v = [summ["blind_summary"][a]["retain_match_p4"] for a in arms4]
    new_v = [summ["blind_summary"][a]["new_match_p4"] for a in arms4]
    ax.bar(x - 0.25, p3_v, 0.24, label="Before P4 (m=0..3)", color="#94a3b8")
    ax.bar(x, ret_v, 0.24, label="After P4 Retain (m=0..3)", color="#059669")
    ax.bar(x + 0.25, new_v, 0.24, label="New Learned (m=7..8)", color="#2563eb")
    ax.set_xticks(x)
    ax.set_xticklabels(short4, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("4. Zero-Shot Continual Learning (Phase 4)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5)

    # Panel 5: Zero-Shot Phase 5 Mid-Life Vocal-Tract Injury Self-Healing
    ax = axes[1, 1]
    ib = [summ["blind_summary"][a]["injured_before"] for a in arms4]
    ia = [summ["blind_summary"][a]["injured_after"] for a in arms4]
    ax.bar(x - 0.18, ib, 0.34, label="Right After Throat Injury", color="#ef4444")
    ax.bar(x + 0.18, ia, 0.34, label="After Online Self-Healing", color="#10b981")
    for i in range(4):
        ax.text(x[i] + 0.18, ia[i] + 0.02, f"+{ia[i]-ib[i]:.2f}", ha="center", va="bottom", fontsize=8, color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels(short4, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("5. Zero-Shot Vocal Injury Self-Healing (Phase 5)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 6: Causal Ablations & M32 Capacity Scaling
    ax = axes[1, 2]
    ab_names = ["D_DivEps0_GrowMyelin", "D_M32", "D_NoPlastic", "D_ShuffledDemo"]
    ab_lbls = ["D Full\n(cap=16)", "D Scaled\n(cap=32)", "D Frozen\n(NoPlastic)", "D Shuffled\nDemo"]
    xa = np.arange(4)
    ax.bar(xa - 0.18, [summ["blind_summary"][k]["mastered_match"] for k in ab_names], 0.34,
           label="Mastered Match", color="#2563eb")
    ax.bar(xa + 0.18, [summ["blind_summary"][k]["unseen_silence_rate"] for k in ab_names], 0.34,
           label="Unseen Silence", color="#059669")
    ax.set_xticks(xa)
    ax.set_xticklabels(ab_lbls, fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_title("6. Causal Controls & Zero-Shot Scaling", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("AV-1: Tokenizer-Free Dimensionless Audio-Visual StreamDNA (2x2 Factorial, 32 Sealed Blind Seeds FP64)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = work_dir / "figures" / "av1_audiovisual_streamdna.png"
    plt.savefig(out_path, dpi=180)
    print(f"Saved figure: {out_path}", flush=True)

if __name__ == "__main__":
    main()
