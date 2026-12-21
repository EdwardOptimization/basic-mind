#!/usr/bin/env python3
"""Generate 6-panel publication figure for AV-4 Kindergarten Depth & Capacity Scaling."""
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
            evo.setdefault(r["arm"], {}).setdefault(int(r["gen"]), []).append(float(r["sent_unseen"]))

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8), dpi=160)
    fig.suptitle("AV-4 Kindergarten/Primary Stage: Cortical Depth (L1→L2) × Capacity (8→128) + 2-Syllable Sentences + Silent Inner Speech (32 Blind Seeds FP64)",
                 fontsize=13, fontweight="bold", y=0.98)

    colors = {"A_Depth1_Flat": "#6b7280", "B_Depth2_NoInner": "#2563eb", "C_Depth2_Kindergarten": "#059669"}
    labels = {
        "A_Depth1_Flat": "A: Depth-1 Flat (Infant, 308 B)",
        "B_Depth2_NoInner": "B: Depth-2 L1→L2 NoInner (328 B)",
        "C_Depth2_Kindergarten": "C: Depth-2 + Silent Inner Speech (336 B)",
    }

    # 1. Evolution of 2-Syllable UNSEEN Sentence Generalization
    ax = axes[0, 0]
    for arm in colors:
        gens = sorted(evo[arm].keys())
        ax.plot(gens, [np.mean(evo[arm][g]) for g in gens], lw=2.3, color=colors[arm], label=labels[arm])
    ax.set_title("1. Zero-Shot UNSEEN 2-Syllable Sentences Over Evolution", fontweight="bold")
    ax.set_xlabel("Generation"); ax.set_ylabel("UNSEEN 2-Syllable Full Match (√(S1·S2))")
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.25); ax.legend(fontsize=8.2, loc="lower right")

    # 2. Depth=1 vs Depth=2 on 2-Syllable Sentences (Syl1, Syl2, Unseen Full)
    ax = axes[0, 1]
    arms = ["A_Depth1_Flat", "B_Depth2_NoInner", "C_Depth2_Kindergarten"]
    x = np.arange(3); w = 0.25
    s1 = [bs[a]["sent_seen_syl1"] for a in arms]
    s2 = [bs[a]["sent_seen_syl2"] for a in arms]
    uf = [bs[a]["sent_unseen_full"] for a in arms]
    ax.bar(x - w, s1, w, color="#3b82f6", label="Seen Syllable 1")
    ax.bar(x,     s2, w, color="#0ea5e9", label="Seen Syllable 2")
    ax.bar(x + w, uf, w, color="#059669", label="4 UNSEEN Sentences (Full)")
    for i in range(3):
        ax.text(x[i] + w, uf[i] + 0.02, f"{uf[i]:.2f}", ha="center", fontsize=9, fontweight="bold", color="#065f46")
    ax.set_xticks(x); ax.set_xticklabels(["A\nDepth-1\nFlat", "B\nDepth-2\nNoInner", "C\nDepth-2\nKindergarten"], fontsize=8.8)
    ax.set_ylim(0, 1.15); ax.set_title("2. Why Depth Matters: Temporal 2-Syllable Chaining", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.2)

    # 3. 2-Step Silent Inner-Speech Reasoning (X -> [u===0 S1] -> S2) + OOD Silence
    ax = axes[0, 2]
    ic = [bs[a]["inner_chain"] for a in arms]
    gl = [bs[a]["glyph_retain"] for a in arms]
    os_ = [bs[a]["ood_silence"] for a in arms]
    ax.bar(x - w, ic, w, color="#7c3aed", label="2-Step Inner Speech (X→S1→S2)")
    ax.bar(x,     gl, w, color="#f59e0b", label="8 Nonlinear Glyphs")
    ax.bar(x + w, os_, w, color="#10b981", label=">1 OOD Silence Rate")
    for i in range(3):
        ax.text(x[i] - w, ic[i] + 0.02, f"{ic[i]:.2f}", ha="center", fontsize=9, fontweight="bold", color="#5b21b6")
    ax.set_xticks(x); ax.set_xticklabels(["A\nDepth-1", "B\nDepth-2\nNoInner", "C\nDepth-2\n+Inner"], fontsize=8.8)
    ax.set_ylim(0, 1.15); ax.set_title("3. Silent Inner-Speech Reasoning (max|u|=0) & OOD Silence", fontweight="bold")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.0)

    # 4. Scaling Up 8 -> 16 -> 32 -> 64 -> 128 on 64 Complex Nonlinear Glyphs
    caps = [8, 16, 32, 64, 128]
    cx = np.arange(len(caps))
    ax = axes[1, 0]
    cm = [bs[f"C_Scale_Cap{c}"]["glyph64_mastered"] for c in caps]
    am = [bs[f"A_Scale_Cap{c}"]["glyph64_mastered"] for c in caps]
    ax.plot(cx, cm, "-o", lw=2.6, ms=7, color="#059669", label="C (Depth-2, 336 B)")
    ax.plot(cx, am, "--s", lw=2.2, ms=6.5, color="#6b7280", label="A (Depth-1, 308 B)")
    for i in range(len(caps)):
        ax.text(cx[i], cm[i] + 2.0, f"{cm[i]:.1f}/64", ha="center", fontsize=8.5, fontweight="bold", color="#065f46")
    ax.set_xticks(cx); ax.set_xticklabels([str(c) for c in caps])
    ax.set_ylim(0, 68); ax.set_xlabel("L2 Microcolumn Capacity (SAME Frozen DNA!)")
    ax.set_ylabel("Mastered Nonlinear Glyphs (/64)")
    ax.set_title("4. Capacity Scaling 8→128: 64 Complex Glyphs Lifelong", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.5, loc="upper left")

    # 5. Early-16 Anti-Forgetting Across Capacity Scaling 8 -> 128
    ax = axes[1, 1]
    ce = [bs[f"C_Scale_Cap{c}"]["glyph64_early16"] for c in caps]
    ae = [bs[f"A_Scale_Cap{c}"]["glyph64_early16"] for c in caps]
    cc = [bs[f"C_Scale_Cap{c}"]["glyph64_cols"] for c in caps]
    ax.plot(cx, ce, "-o", lw=2.6, ms=7, color="#059669", label="C Early-16 Retention")
    ax.plot(cx, ae, "--s", lw=2.2, ms=6.5, color="#6b7280", label="A Early-16 Retention")
    for i in range(len(caps)):
        ax.text(cx[i], ce[i] + 0.035, f"{ce[i]:.2f}\n({cc[i]:.0f}c)", ha="center", fontsize=7.8, color="#065f46")
    ax.set_xticks(cx); ax.set_xticklabels([str(c) for c in caps])
    ax.set_ylim(0, 1.05); ax.set_xlabel("L2 Microcolumn Capacity (SAME Frozen DNA!)")
    ax.set_ylabel("Early-16 Retention After 48 More Glyphs")
    ax.set_title("5. Large-Scale Anti-Forgetting Across 8→128 Scaling", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.5, loc="lower right")

    # 6. Scaled 6x6 = 36 2-Syllable Sentences (12 HELD-OUT UNSEEN 2-Syllable Sentences!)
    ax = axes[1, 2]
    c6 = [bs[f"C_Scale_Cap{c}"]["sent6x6_unseen"] for c in caps]
    a6 = [bs[f"A_Scale_Cap{c}"]["sent6x6_unseen"] for c in caps]
    ax.plot(cx, c6, "-o", lw=2.6, ms=7, color="#2563eb", label="C (Depth-2) 6×6 UNSEEN Sentences (12)")
    ax.plot(cx, a6, "--s", lw=2.2, ms=6.5, color="#6b7280", label="A (Depth-1) 6×6 UNSEEN Sentences")
    for i in range(len(caps)):
        ax.text(cx[i], c6[i] + 0.03, f"{c6[i]:.2f}", ha="center", fontsize=8.5, fontweight="bold", color="#1d4ed8")
        ax.text(cx[i], a6[i] - 0.06, f"{a6[i]:.2f}", ha="center", fontsize=8, color="#4b5563")
    ax.set_xticks(cx); ax.set_xticklabels([str(c) for c in caps])
    ax.set_ylim(0, 1.05); ax.set_xlabel("L2 Microcolumn Capacity (SAME Frozen DNA!)")
    ax.set_ylabel("UNSEEN 2-Syllable Sentence Match")
    ax.set_title("6. Scaling 6×6 2-Syllable Sentences: Depth-2 vs Depth-1", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.2, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = FIG / "av4_kindergarten_depth_sequence.png"
    plt.savefig(out_p, dpi=160)
    print(f"[PLOT] Saved {out_p}", flush=True)

if __name__ == "__main__":
    main()
