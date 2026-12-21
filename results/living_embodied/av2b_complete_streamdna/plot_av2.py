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

    arms4 = ["A_NoSoc_NoDream", "B_NoSoc_Dream", "C_Soc_NoDream", "D_Soc_Dream"]
    lbl4 = ["A: Base\n(NoSoc/NoDream)", "B: +Subvocal\nDream", "C: +Social\nSmile", "D: Full AV2\n(Soc+Dream)"]
    col4 = ["#6b7280", "#2563eb", "#f59e0b", "#059669"]

    fig, axes = plt.subplots(2, 3, figsize=(17, 10), dpi=180)
    fig.patch.set_facecolor("white")

    # 1. Evolution
    ax = axes[0, 0]
    for a, l, c in zip(arms4, ["A Base", "B +Dream", "C +Social", "D Full"], col4):
        gs = sorted(set(int(r["gen"]) for r in evo if r["arm"] == a))
        ys = [np.mean([float(r["mean_fit"]) for r in evo if r["arm"] == a and int(r["gen"]) == g]) for g in gs]
        ax.plot(gs, ys, label=l, color=c, lw=2.2)
    ax.set_title("1. Colab L4 Evolution (819,200 Lives)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Generation"); ax.set_ylabel("Mean Fitness"); ax.grid(alpha=0.25); ax.legend(fontsize=8)

    # 2. Subvocal Dream Replay Consolidation (Before vs After Quiet Rest)
    ax = axes[0, 1]
    x = np.arange(4)
    ax.bar(x - 0.18, [bs[a]["imit_before"] for a in arms4], 0.34, label="Before Quiet Rest", color="#94a3b8")
    ax.bar(x + 0.18, [bs[a]["imit_after"] for a in arms4], 0.34, label="After Overt-Silent Dream", color="#2563eb")
    for i, a in enumerate(arms4):
        dg = bs[a]["dream_gain"]
        ax.text(x[i] + 0.18, bs[a]["imit_after"] + 0.02, f"{dg:+.2f}", ha="center", va="bottom", fontsize=8, color="#1e3a8a")
    ax.set_xticks(x); ax.set_xticklabels(lbl4, fontsize=8); ax.set_ylim(0, 1.08)
    ax.set_title("2. Hippocampal Subvocal Dream Replay", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

    # 3. Caregiver Social Smile Learning (Zero Audio Demo!)
    ax = axes[0, 2]
    vals = [bs[a]["social_match"] for a in arms4]
    bars = ax.bar(x, vals, 0.5, color=col4)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(lbl4, fontsize=8); ax.set_ylim(0, 1.05)
    ax.set_title("3. Pure Caregiver Social-Smile Learning (No Audio Demo)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # 4. Active Software Foveal Gaze Causality + 3-Zone Anti-Hallucination
    ax = axes[1, 0]
    cats = ["D Full\n(Active Gaze)", "D NoGaze\n(Frozen Fovea)", "D NoPlastic\n(Frozen Syn)"]
    ks = ["D_Soc_Dream", "D_NoGaze", "D_NoPlastic"]
    xg = np.arange(3)
    ax.bar(xg - 0.25, [bs[k]["gaze_acuity"] for k in ks], 0.24, label="2D Foveal Acuity", color="#059669")
    ax.bar(xg, [bs[k]["imit_after"] for k in ks], 0.24, label="Imitation Match", color="#2563eb")
    ax.bar(xg + 0.25, [bs[k]["unseen_silence"] for k in ks], 0.24, label=">1 Silence Rate", color="#f59e0b")
    ax.set_xticks(xg); ax.set_xticklabels(cats, fontsize=8.5); ax.set_ylim(0, 1.15)
    ax.set_title("4. Active Software Gaze & Anti-Hallucination", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5)

    # 5. Zero-Shot 20-Concept Lifelong Scaling (Same 312 B DNA: Cap 8 vs 16 vs 32!)
    ax = axes[1, 1]
    sc_ks = ["D_Cap8_Scale20", "D_Soc_Dream", "D_Cap32_Scale20"]
    sc_lb = ["Same 312 B DNA\ncap = 8", "Same 312 B DNA\ncap = 16", "Same 312 B DNA\ncap = 32"]
    xs = np.arange(3)
    m20 = [bs[k]["scale20_match"] for k in sc_ks]
    c20 = [bs[k]["scale20_mastered"] / 20.0 for k in sc_ks]
    ax.bar(xs - 0.18, m20, 0.34, label="20-Concept Mean Match", color="#2563eb")
    ax.bar(xs + 0.18, c20, 0.34, label="Fraction Mastered (>=0.65)", color="#059669")
    for i, k in enumerate(sc_ks):
        ax.text(xs[i] - 0.18, m20[i] + 0.02, f"{m20[i]:.2f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(xs[i] + 0.18, c20[i] + 0.02, f"{bs[k]['scale20_mastered']:.1f}/20", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels(sc_lb, fontsize=8.5); ax.set_ylim(0, 1.15)
    ax.set_title("5. Zero-Shot 20-Concept Capacity Scaling (Same 312 B DNA)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5)

    # 6. Two-Agent Zero-Tokenizer Continuous Acoustic Dialogue
    ax = axes[1, 2]
    dk = ["D_Soc_Dream", "D_MutedDialogue"]
    dl = ["Two-Agent Live\nContinuous Sound", "Muted Channel\nSham Control"]
    xd = np.arange(2)
    ax.bar(xd - 0.16, [bs[k]["dialogue_acc"] for k in dk], 0.30, label="Blind Listener Accuracy", color="#059669")
    ax.bar(xd + 0.16, [bs[k]["dialogue_cos"] for k in dk], 0.30, label="Cross-Throat Acoustic Cos", color="#2563eb")
    for i, k in enumerate(dk):
        ax.text(xd[i] - 0.16, bs[k]["dialogue_acc"] + 0.02, f"{bs[k]['dialogue_acc']*100:.1f}%", ha="center", va="bottom", fontsize=9)
        ax.text(xd[i] + 0.16, bs[k]["dialogue_cos"] + 0.02, f"{bs[k]['dialogue_cos']:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xd); ax.set_xticklabels(dl, fontsize=9); ax.set_ylim(0, 1.15)
    ax.set_title("6. Two-Agent Zero-Tokenizer Acoustic Dialogue", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

    fig.suptitle("AV-2b: Complete AV-StreamDNA (Active Gaze + Unified Social Smile + 1-Shot Subvocal Dream + 20-Concept Scaling + Dialogue)",
                 fontsize=12.2, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = wd / "figures" / "av2b_complete_streamdna.png"
    plt.savefig(out, dpi=180)
    print("Saved figure:", out, flush=True)

if __name__ == "__main__":
    main()
