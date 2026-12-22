#!/usr/bin/env python3
"""Six-panel scientific figure for AV-8 (10-Muscle Klatt Human Syllables + 24-Band Mel Cochlea)."""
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
    "A_Static_NoDorsal",
    "B_Osc4_NoDorsal",
    "C_Static_Dorsal",
    "D_Full_AV8_HumanSyllable",
]
SHORT = ["A: Static\nNoDorsal", "B: Osc4\nNoDorsal", "C: Static\n+Dorsal", "D: Full AV-8\n(Osc4+Dorsal)"]
COLORS = ["#7f8c8d", "#e67e22", "#2980b9", "#16a085"]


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
    fig.suptitle("AV-8: 10-Muscle Klatt Vocal Tract + 24-Band Mel Cochlea (Zero-Freeze, 400 B StreamDNA)",
                 fontsize=13.5, fontweight="bold", y=0.98)

    # Panel 1: Evolution curves
    ax = axes[0, 0]
    for arm, col, lbl in zip(ARM_ORDER, COLORS, ["A", "B", "C", "D (AV-8)"]):
        if arm in evo_by_arm:
            gs = sorted(evo_by_arm[arm].keys())
            ys = [np.mean(evo_by_arm[arm][g]) for g in gs]
            ax.plot(gs, ys, label=lbl, color=col, lw=2.2)
    ax.set_title("1. From-Scratch PGPE-ClipUp Evolution (mu=0.0)")
    ax.set_xlabel("Generation"); ax.set_ylabel("Top Fitness")
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9)

    # Panel 2: Visual-Cued Syllable Articulation (Total vs Consonant Onset vs Vowel Nucleus)
    ax = axes[0, 1]
    x = np.arange(4); w = 0.25
    tot = [bs[a]["vis_total_cos"] for a in ARM_ORDER]
    ons = [bs[a]["vis_onset_cos"] for a in ARM_ORDER]
    vow = [bs[a]["vis_vowel_cos"] for a in ARM_ORDER]
    ax.bar(x - w, tot, w, label="Full CV (0..440ms)", color="#2c3e50")
    ax.bar(x,     ons, w, label="Consonant Onset (0..180ms)", color="#e74c3c")
    ax.bar(x + w, vow, w, label="Vowel Nucleus (200..440ms)", color="#27ae60")
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 1.08); ax.set_ylabel("24-Mel Cosine")
    ax.set_title("2. Pure Visual-Cued Recall (ZERO Audio Prompt)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel 3: 6-Way Phonetic & Consonant-Onset Identification Accuracy
    ax = axes[0, 2]
    id_f = [bs[a]["vis_id_acc"] * 100 for a in ARM_ORDER]
    id_o = [bs[a]["onset_id_acc"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.18, id_f, 0.34, label="Full 6-Syllable ID %", color="#2980b9")
    ax.bar(x + 0.18, id_o, 0.34, label="Consonant-Onset-Only ID %", color="#c0392b")
    for i, (vf, vo) in enumerate(zip(id_f, id_o)):
        ax.text(i - 0.18, vf + 2, f"{vf:.0f}%", ha="center", fontsize=8)
        ax.text(i + 0.18, vo + 2, f"{vo:.0f}%", ha="center", fontsize=8)
    ax.axhline(100.0 / 6.0, ls="--", color="gray", lw=1, label="Chance (16.7%)")
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 114); ax.set_ylabel("Accuracy (%)")
    ax.set_title("3. Unfakeable Dynamic Consonant vs Vowel ID")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel 4: Zero-Shot Unseen Consonant x Vowel Echo (mi, ba, su, ta)
    ax = axes[1, 0]
    ue = [bs[a]["unseen_echo_cos"] for a in ARM_ORDER]
    uo = [bs[a]["unseen_onset_cos"] for a in ARM_ORDER]
    ax.bar(x - 0.18, ue, 0.34, label="Unseen CV Full Cos", color="#16a085")
    ax.bar(x + 0.18, uo, 0.34, label="Unseen CV Onset Cos", color="#8e44ad")
    for i, (ve, vo) in enumerate(zip(ue, uo)):
        ax.text(i - 0.18, ve + 0.02, f"{ve:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.18, vo + 0.02, f"{vo:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 1.10); ax.set_ylabel("24-Mel Cosine")
    ax.set_title("4. Zero-Shot Unseen CV Echo (mi, ba, su, ta)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel 5: 2-Syllable Words ("ma-ma", "pa-pa", "sa-sa", "di-di") + OOD Honest Silence
    ax = axes[1, 1]
    w2 = [bs[a]["word2_cos"] * 100 for a in ARM_ORDER]
    sil = [bs[a]["ood_silence"] * 100 for a in ARM_ORDER]
    ax.bar(x - 0.18, w2, 0.34, label="2-Syllable Word Match (%)", color="#34495e")
    ax.bar(x + 0.18, sil, 0.34, label="OOD Honest Silence (%)", color="#27ae60")
    for i, (v1, v2) in enumerate(zip(w2, sil)):
        ax.text(i - 0.18, v1 + 2, f"{v1:.1f}", ha="center", fontsize=8)
        ax.text(i + 0.18, v2 + 2, f"{v2:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(SHORT, fontsize=8.5)
    ax.set_ylim(0, 128); ax.set_ylabel("Score (%)")
    ax.set_title("5. 2-Syllable Reduplication & OOD Silence")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)

    # Panel 6: Real 16 kHz Spectrogram Preview (if available) or Paired Holm Summary
    ax = axes[1, 2]
    real_p = RES / "real_16khz_speech_metrics.json"
    if real_p.exists():
        with open(real_p) as f:
            rm = json.load(f)
        lbls = ["Full\nCos", "Onset\nCos", "Vowel\nCos", "Unseen\nCV"]
        d_vals = [rm["arms"]["D_Full_AV8_HumanSyllable"]["vis_total_cos"],
                  rm["arms"]["D_Full_AV8_HumanSyllable"]["vis_onset_cos"],
                  rm["arms"]["D_Full_AV8_HumanSyllable"]["vis_vowel_cos"],
                  rm["arms"]["D_Full_AV8_HumanSyllable"]["unseen_echo_cos"]]
        c_vals = [rm["arms"]["C_Static_Dorsal"]["vis_total_cos"],
                  rm["arms"]["C_Static_Dorsal"]["vis_onset_cos"],
                  rm["arms"]["C_Static_Dorsal"]["vis_vowel_cos"],
                  rm["arms"]["C_Static_Dorsal"]["unseen_echo_cos"]]
        a_vals = [rm["arms"]["A_Static_NoDorsal"]["vis_total_cos"],
                  rm["arms"]["A_Static_NoDorsal"]["vis_onset_cos"],
                  rm["arms"]["A_Static_NoDorsal"]["vis_vowel_cos"],
                  rm["arms"]["A_Static_NoDorsal"]["unseen_echo_cos"]]
        xx = np.arange(4)
        ax.bar(xx - 0.24, a_vals, 0.24, label="A (Real 16kHz)", color="#7f8c8d")
        ax.bar(xx,        c_vals, 0.24, label="C (Real 16kHz)", color="#2980b9")
        ax.bar(xx + 0.24, d_vals, 0.24, label="D (Real 16kHz)", color="#16a085")
        ax.set_xticks(xx); ax.set_xticklabels(lbls, fontsize=8.5)
        ax.set_ylim(0, 1.15); ax.set_ylabel("Real 16 kHz 24-Mel Cos")
        ax.set_title("6. Live Real-16kHz Klatt+Cochlea Transfer")
        ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, fontsize=8, loc="upper left")
    else:
        rows = list(csv.DictReader(open(RES / "paired_holm.csv")))
        top_r = rows[:8]
        y_pos = np.arange(len(top_r))
        diffs = [float(r["mean_diff"]) for r in top_r]
        cols = ["#16a085" if r["sig_005"] == "True" else "#95a5a6" for r in top_r]
        ax.barh(y_pos, diffs, color=cols)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([r["contrast"] for r in top_r], fontsize=7.5)
        ax.invert_yaxis()
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"6. Paired Holm Contrasts ({summ['holm_significant']}/{summ['holm_total']} sig)")
        ax.grid(axis="x", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = FIG / "av8_human_syllable_vocal_tract.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Saved {out_png}")


if __name__ == "__main__":
    main()
