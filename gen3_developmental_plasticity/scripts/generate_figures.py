"""
Programmatically generates the 4 publication-grade release figures from the archived JSON
artifacts under `results/` (ZERO hardcoded summary arrays; Figure 1 additionally overlays the
documented `54.7%` historical V2.6 chamfer-rescore scalar reference line since per-trial chamfer
forces are not stored inside `v26_dexterous_benchmark_results.json`).

Usage (from repository root):
    PYTHONPATH=. python scripts/generate_figures.py
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG_DIR = ROOT / "figures"


def _load_json(rel: str) -> dict:
    return json.loads((RES / rel).read_text(encoding="utf-8"))


def _style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 200,
    })


def make_fig1_v2_dense_wall_and_fguard() -> pathlib.Path:
    v23 = _load_json("embodied_v2/v23_dexterous_benchmark_results.json")["summary"]
    v26 = _load_json("embodied_v2/v26_dexterous_benchmark_results.json")["summary"]
    v3b = _load_json("developmental_v3/phase6a_bis/v3b_benchmark_results.json")["multi_seed_summary"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Panel A: V2.3 f_guard & Wake-Sleep vs Baselines (P1, OOD, P3 Disguise, Damage)
    ax = axes[0]
    arms_v23 = [
        ("FrozenSlowBase", "Frozen\nBase"),
        ("OnlineAdam_Latent", "Online\nAdam"),
        ("V23_InEpOnly", "V2.3\nInEpOnly"),
        ("V23_Cortical_NoPhase_Abl", "V2.3\nNoPhase"),
        ("V23_Embodied_Full", "V2.3\nFull"),
    ]
    x = np.arange(len(arms_v23))
    w = 0.25
    p1 = [v23[k]["p1_h90_mean"] * 100 for k, _ in arms_v23]
    ood = [v23[k]["p2_ood_all_mean"] * 100 for k, _ in arms_v23]
    dmg = [v23[k]["p1_dmg_mean"] * 100 for k, _ in arms_v23]

    b1 = ax.bar(x - w, p1, w, label="P1 Familiar H90 (%)", color="#2563eb")
    b2 = ax.bar(x, ood, w, label="P2 OOD Generalization (%)", color="#0d9488")
    b3 = ax.bar(x + w, dmg, w, label="P1 Damage Rate (%)", color="#dc2626")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms_v23])
    ax.set_ylim(0, 92)
    ax.set_ylabel("Rate (%)")
    ax.set_title("A. Track 1 (V2.3): Latent Neuromod + Hardware f_guard")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel B: Single Dense Core Wall (V2.6 & V3 6A-bis) vs Modular Fast/Slow Hierarchy
    ax = axes[1]
    labels = [
        "V2.6 Full\n(Archived*)",
        "V3 6A-bis\nFixed Dense",
        "V3 6A-bis\nFixed Infant",
        "V3 6A-bis\nDevGrow Hybrid",
        "V3 6A-bis\nFixed Expanded",
    ]
    p1_b = [
        v26["V26_Embodied_Full"]["p1_h90_mean"] * 100,
        v3b["Fixed_Dense_Day0"]["p1_h90_mean"]["mean"] * 100,
        v3b["Fixed_Infant"]["p1_h90_mean"]["mean"] * 100,
        v3b["DevGrow_Hybrid"]["p1_h90_mean"]["mean"] * 100,
        v3b["Fixed_Expanded_Day0"]["p1_h90_mean"]["mean"] * 100,
    ]
    ood_b = [
        v26["V26_Embodied_Full"]["p2_ood_all_mean"] * 100,
        v3b["Fixed_Dense_Day0"]["p2a_clean_all_mean"]["mean"] * 100,
        v3b["Fixed_Infant"]["p2a_clean_all_mean"]["mean"] * 100,
        v3b["DevGrow_Hybrid"]["p2a_clean_all_mean"]["mean"] * 100,
        v3b["Fixed_Expanded_Day0"]["p2a_clean_all_mean"]["mean"] * 100,
    ]
    dmg_b = [
        v26["V26_Embodied_Full"]["p1_dmg_mean"] * 100,
        v3b["Fixed_Dense_Day0"]["p1_dmg_mean"]["mean"] * 100,
        v3b["Fixed_Infant"]["p1_dmg_mean"]["mean"] * 100,
        v3b["DevGrow_Hybrid"]["p1_dmg_mean"]["mean"] * 100,
        v3b["Fixed_Expanded_Day0"]["p1_dmg_mean"]["mean"] * 100,
    ]
    xb = np.arange(len(labels))
    b1 = ax.bar(xb - w, p1_b, w, label="P1 Familiar H90 (%)", color="#2563eb")
    b2 = ax.bar(xb, ood_b, w, label="Clean OOD (%)", color="#0d9488")
    b3 = ax.bar(xb + w, dmg_b, w, label="P1 Damage (%)", color="#dc2626")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    # Honest dashed line showing Codex chamfer-adjusted V2.6 rescore (54.7% P1, 24.0% dmg)
    ax.axhline(54.7, color="#7c3aed", linestyle=":", linewidth=1.4, label="V2.6 Chamfer-Rescored P1 (54.7%, Codex)")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Rate (%)")
    ax.set_title("B. Single Dense Core Squeeze Wall vs Modular V3 (Bans 1–6)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")

    fig.suptitle("Figure 1: Track 1 (V2) Saturation Wall & Track 2 (V3 6A-bis) Zero-Crutch Modular Breakout", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "fig1_v2_dense_wall_and_fguard.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_v3_growth_and_pruning_tradeoff() -> pathlib.Path:
    v3b = _load_json("developmental_v3/phase6a_bis/v3b_benchmark_results.json")["multi_seed_summary"]
    d2 = _load_json("developmental_v3/phase6d/v3_6d2_benchmark_results.json")
    wk = d2["exp_6d2a_postprune_wakeup_shock"]
    f2a = d2["exp_6d2a_final_cold_summary"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Panel A: 6A-bis Strict Zero-Diff Iso-Interaction (62,421 eps/arm)
    ax = axes[0]
    arms_6ab = [
        ("Fixed_Dense_Day0", "Fixed\nDense"),
        ("DevGrow_DepthStack", "Grow\nDepth"),
        ("DevGrow_Hybrid_NoStiff", "Hybrid\nNoStiff"),
        ("DevGrow_WidthMitosis", "Grow\nWidth"),
        ("Fixed_Infant", "Fixed\nInfant"),
        ("DevGrow_Hybrid", "DevGrow\nHybrid"),
        ("Fixed_Expanded_Day0", "Fixed\nExpanded"),
    ]
    x = np.arange(len(arms_6ab))
    w = 0.27
    p1 = [v3b[k]["p1_h90_mean"]["mean"] * 100 for k, _ in arms_6ab]
    c_ood = [v3b[k]["p2a_clean_all_mean"]["mean"] * 100 for k, _ in arms_6ab]
    cl_ood = [v3b[k]["p2b_clutter_all_mean"]["mean"] * 100 for k, _ in arms_6ab]
    ax.bar(x - w, p1, w, label="P1 Familiar (%)", color="#1d4ed8")
    ax.bar(x, c_ood, w, label="P2a Clean OOD (%)", color="#0d9488")
    ax.bar(x + w, cl_ood, w, label="P2b Paired Clutter OOD (%)", color="#f59e0b")
    for i in range(len(arms_6ab)):
        ax.text(x[i] - w, p1[i] + 1.0, f"{p1[i]:.0f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[i] + w, cl_ood[i] + 1.0, f"{cl_ood[i]:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms_6ab], fontsize=8.5)
    ax.set_ylim(0, 78)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("A. Phase 6A-bis: Strict Iso-Interaction (62,421 eps/arm)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel B: 6D-2A Zero-Extra-Probe Pruning: Wakeup Protection vs Final COLD Recovery (1,832p)
    ax = axes[1]
    cats = ["Wakeup Pre\n(/100)", "Wakeup Post\n(/100)", "Wakeup New\nDamages", "Final P1\n(/100)", "Final Clean\nOOD (/80)", "Final Clutter\nOOD (/80)"]
    raw_vals = [
        wk["RawPrune"]["pre_succ"],
        wk["RawPrune"]["post_succ"],
        wk["RawPrune"]["damage_flips"],
        f2a["Homeostasis_RawPrune"]["P1"]["success"],
        f2a["Homeostasis_RawPrune"]["P2a_CleanOOD"]["success"],
        f2a["Homeostasis_RawPrune"]["P2b_ClutterOOD"]["success"],
    ]
    dis_vals = [
        wk["DistilledPrune"]["pre_succ"],
        wk["DistilledPrune"]["post_succ"],
        wk["DistilledPrune"]["damage_flips"],
        f2a["Homeostasis_DistilledPrune"]["P1"]["success"],
        f2a["Homeostasis_DistilledPrune"]["P2a_CleanOOD"]["success"],
        f2a["Homeostasis_DistilledPrune"]["P2b_ClutterOOD"]["success"],
    ]
    fix_vals = [
        np.nan,
        np.nan,
        np.nan,
        f2a["Fixed_Expanded_Day0"]["P1"]["success"],
        f2a["Fixed_Expanded_Day0"]["P2a_CleanOOD"]["success"],
        f2a["Fixed_Expanded_Day0"]["P2b_ClutterOOD"]["success"],
    ]
    x2 = np.arange(len(cats))
    w2 = 0.26
    ax.bar(x2 - w2, raw_vals, w2, label="Homeostasis_RawPrune (1,832p)", color="#f97316")
    ax.bar(x2, dis_vals, w2, label="Homeostasis_DistilledPrune (1,832p)", color="#0ea5e9")
    ax.bar(x2[3:] + w2, fix_vals[3:], w2, label="Fixed_Expanded_Day0 (1,832p)", color="#64748b")
    for i in range(len(cats)):
        ax.text(x2[i] - w2, raw_vals[i] + 1.0, f"{int(raw_vals[i])}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x2[i], dis_vals[i] + 1.0, f"{int(dis_vals[i])}", ha="center", va="bottom", fontsize=7.5)
        if i >= 3:
            ax.text(x2[i] + w2, fix_vals[i] + 1.0, f"{int(fix_vals[i])}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, 74)
    ax.set_ylabel("Episode Count")
    ax.set_title("B. Phase 6D-2A: Immediate Wakeup Protection vs Recovery Trade-Off")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")

    fig.suptitle("Figure 2: Zero-Shock Developmental Growth (6A-bis) & Zero-Probe REM Pruning Trade-Off (6D-2A)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "fig2_v3_growth_and_pruning_tradeoff.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_v3_organ_grafting_causal() -> pathlib.Path:
    d2 = _load_json("developmental_v3/phase6d/v3_6d2_benchmark_results.json")
    d1 = d2["exp_6d2b_day1_wakeup_audit"]
    f2b = d2["exp_6d2b_final_cold_summary"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Panel A: Day-1 Physical 6-Actuator Wrist Wakeup Audit (60 Legacy trials)
    ax = axes[0]
    d1_arms = [
        ("NoGraft_LegacyBody", "Parent\n(4-DoF)"),
        ("SleepGraft_Reg", "SleepGraft_Reg\n(5-DoF Day-1)"),
        ("NaiveRandomGraft", "NaiveRandom\n(5-DoF Day-1)"),
        ("Retrain_Scratch_NewBody", "Scratch\n(5-DoF Day-1)"),
    ]
    x = np.arange(len(d1_arms))
    w = 0.25
    succ = [d1[k]["succ"] for k, _ in d1_arms]
    flips = [d1[k]["outcome_flips_vs_parent"] for k, _ in d1_arms]
    dflips = [d1[k]["damage_flips_vs_parent"] for k, _ in d1_arms]
    ax.bar(x - w, succ, w, label="Legacy Success (/60)", color="#16a34a")
    ax.bar(x, flips, w, label="Outcome Flips vs Parent", color="#f59e0b")
    ax.bar(x + w, dflips, w, label="New Damage Flips", color="#dc2626")
    for i in range(len(d1_arms)):
        ax.text(x[i] - w, succ[i] + 0.8, f"{succ[i]}", ha="center", va="bottom", fontsize=8)
        ax.text(x[i], flips[i] + 0.8, f"{flips[i]}", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + w, dflips[i] + 0.8, f"{dflips[i]}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in d1_arms], fontsize=8.5)
    ax.set_ylim(0, 48)
    ax.set_ylabel("Episodes (/60)")
    ax.set_title("A. Day-1 Wakeup on Real 6-Actuator Legacy Bodies")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel B: Post-Era-2 COLD Evaluation + Causal Organ Ablation (120 trials)
    ax = axes[1]
    b_arms = [
        ("Retrain_Scratch_NewBody", "Retrain\nScratch"),
        ("NoGraft_LegacyBody", "NoGraft\nLegacy"),
        ("NaiveRandomGraft", "Naive\nRandom"),
        ("Graft_ChannelAblated", "Graft\nAblated"),
        ("SleepGraft_Reg", "SleepGraft\nReg (Full)"),
    ]
    xb = np.arange(len(b_arms))
    leg = [f2b[k]["LegacyRetention"]["success"] for k, _ in b_arms]
    bay = [f2b[k]["BayonetTwistLock"]["success"] for k, _ in b_arms]
    dmg = [f2b[k]["Combined"]["damaged"] for k, _ in b_arms]
    ax.bar(xb - 0.16, leg, 0.34, label="Legacy Retention (/60)", color="#2563eb")
    ax.bar(xb - 0.16, bay, 0.34, bottom=leg, label="Bayonet Twist-Lock (/60)", color="#0ea5e9")
    ax.bar(xb + 0.20, dmg, 0.28, label="Total Damaged (/120)", color="#dc2626")
    for i in range(len(b_arms)):
        tot = leg[i] + bay[i]
        ax.text(xb[i] - 0.16, tot + 1.2, f"{tot}/120", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.text(xb[i] + 0.20, dmg[i] + 1.2, f"d{dmg[i]}", ha="center", va="bottom", fontsize=8, color="#991b1b")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in b_arms], fontsize=8.5)
    ax.set_ylim(0, 88)
    ax.set_ylabel("Episodes")
    ax.set_title("B. Post-Era-2 COLD Performance & Causal Organ Knockout")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("Figure 3: Phase 6D-2B 5-DoF Torque-Wrist Organ Grafting (Day-1 Safety & Positive Causal Net Gain)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "fig3_v3_organ_grafting_causal.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4_v3_multistep_wm_shadow_5arm() -> pathlib.Path:
    d1 = _load_json("developmental_v3/phase6d/v3_6d1_benchmark_results.json")
    s_arm = d1["summary_by_arm"]
    arms = [
        ("WakeSleep_Naive", "WakeSleep\nNaive"),
        ("OneStep_Linear_Abl", "OneStep\nAblation"),
        ("MultiStep_WM_MentalOnly", "MultiStep\nMentalOnly"),
        ("MultiStep_WM_Plus_Shadow", "MultiStep\n+ 0N Shadow"),
        ("Codex_Fixed2Rule_Control", "Codex\nFixed2Rule*"),
    ]
    panels = ["BlindInterlocks", "ChamferPegs", "DelicateVessels", "HighInertiaNearLimit"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Panel A: Total Successes vs Total Damages (/80) + Extra-Reset Persistence
    ax = axes[0]
    x = np.arange(len(arms))
    w = 0.34
    succ = [s_arm[k]["att2_success"] for k, _ in arms]
    dmg = [s_arm[k]["att2_damaged"] for k, _ in arms]
    b1 = ax.bar(x - w / 2, succ, w, label="Attempt-2 Success (/80)", color="#16a34a")
    b2 = ax.bar(x + w / 2, dmg, w, label="Attempt-2 Damaged (/80)", color="#dc2626")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{int(h)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{int(h)}", ha="center", va="bottom", fontsize=8.5, color="#991b1b")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms], fontsize=8.5)
    ax.set_ylim(0, 50)
    ax.set_ylabel("Episodes (/80 Sealed Worlds)")
    ax.set_title("A. 5-Arm Template-Free Attempt-2 Outcomes (*Uses Oracle Booleans)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel B: Stacked Panel Successes + Persistence Rate annotation
    ax = axes[1]
    colors = ["#7c3aed", "#ea580c", "#0ea5e9", "#059669"]
    bottoms = np.zeros(len(arms))
    for pi, p in enumerate(panels):
        vals = np.array([s_arm[k]["by_panel"][p]["att2_success"] for k, _ in arms], dtype=float)
        ax.bar(x, vals, 0.50, bottom=bottoms, label=f"{p} (/20)", color=colors[pi])
        bottoms += vals
    for i, (k, _) in enumerate(arms):
        ex_s = s_arm[k]["extra_reset_persistence_success"]
        ex_t = s_arm[k]["extra_reset_persistence_total"]
        lbl = f"{ex_s}/{ex_t}" if ex_t > 0 else "0/0"
        ax.text(x[i], bottoms[i] + 0.6, f"ex3: {lbl}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms], fontsize=8.5)
    ax.set_ylim(0, 26)
    ax.set_ylabel("Successes by Panel (/80)")
    ax.set_title("B. Per-Panel Breakdown & 3-Reset Persistence (Shadow=0.0 N)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")

    fig.suptitle("Figure 4: Phase 6D-1 Template-Free Multi-Step Autoregressive WM + 0.0 N Empty-Hand Shadow", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "fig4_v3_multistep_wm_shadow_5arm.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    _style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outs = [
        make_fig1_v2_dense_wall_and_fguard(),
        make_fig2_v3_growth_and_pruning_tradeoff(),
        make_fig3_v3_organ_grafting_causal(),
        make_fig4_v3_multistep_wm_shadow_5arm(),
    ]
    for p in outs:
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
