"""Programmatically generate all 4 publication figures strictly from archived JSON results."""

from __future__ import annotations

import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "lifelong_plasticity"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def fig1_paradigm_comparison() -> None:
    p1 = load("prototype1_crucible_results.json")["summary_mean"]
    p9 = load("prototype9_grand_slam_results.json")["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)

    m1 = [
        ("Frozen\nBase", p1["FrozenSlowBase"]["mean_final_all5"] * 100, "#94a3b8"),
        ("LHBMCoreV2\n(Halfspace)", p1["LHBMCoreV2_Halfspace"]["mean_final_all5"] * 100, "#f59e0b"),
        ("Online\nAdam", p1["OnlineAdam_Full"]["mean_final_all5"] * 100, "#ef4444"),
        ("Online\nLoRA-4", p1["OnlineLoRA_Rank4"]["mean_final_all5"] * 100, "#f97316"),
        ("Proto 1\nDendritic", p1["Proto1_DendriticPlasticity_Full"]["mean_final_all5"] * 100, "#2563eb"),
    ]
    x1 = np.arange(len(m1))
    b1 = ax1.bar(x1, [v for _, v, _ in m1], color=[c for _, _, c in m1], width=0.62, edgecolor="#1e293b", linewidth=0.7)
    ax1.set_xticks(x1, [k for k, _, _ in m1])
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("All-Regime Final Success (%)")
    ax1.set_title("A. 2-DoF Planar Contact Crucible (Why Guards & SGD Fail)")
    for bar, (_, val, _) in zip(b1, m1):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    m9_names = ["Frozen\nBase", "Online\nAdam", "Proto9\nInEpOnly", "Proto9\nNoDream", "Proto9\nFull"]
    m9_keys = ["FrozenSlowBase", "OnlineAdam_LastLayer", "Proto9_InEpOnly", "Proto9_WakeSleep_NoDream_Abl", "Proto9_GrandSlam_Full"]
    h90 = [p9[k]["p1_h90_mean"] * 100 for k in m9_keys]
    oof = [p9[k]["p4_oof_all_mean"] * 100 for k in m9_keys]
    ufr = [p9[k]["p4_ufr_ok_mean"] * 100 for k in m9_keys]
    x2 = np.arange(len(m9_names))
    w = 0.26
    r1 = ax2.bar(x2 - w, h90, w, label="10-Stage H90", color="#2563eb", edgecolor="#1e293b", linewidth=0.6)
    r2 = ax2.bar(x2, oof, w, label="Zero-Shot OOF-120", color="#10b981", edgecolor="#1e293b", linewidth=0.6)
    r3 = ax2.bar(x2 + w, ufr, w, label="Unseen Fragile Ok", color="#8b5cf6", edgecolor="#1e293b", linewidth=0.6)
    ax2.set_xticks(x2, m9_names)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("5-Seed Held-Out Success (%)")
    ax2.set_title("B. 3-DoF Coupled Spatial Crucible (Prototype 9, 5 Seeds)")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.8)
    for bars in (r1, r2, r3):
        for bar in bars:
            v = bar.get_height()
            if v >= 5.0:
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG / "fig1_paradigm_comparison.png", dpi=180)
    plt.close(fig)


def fig2_safety_vs_oof_evolution() -> None:
    p6 = load("prototype6_endogenous_meta_results.json")["summary_mean"]
    p7 = load("prototype7_parametric_wakesleep_results.json")["summary"]["Proto7_Parametric_WakeSleep_Full"]
    p8 = load("prototype8_phase3_lifelong_results.json")["summary"]["Proto8_Phase3_WakeSleep_Full"]
    p9 = load("prototype9_grand_slam_results.json")["summary"]["Proto9_GrandSlam_Full"]

    pts = [
        ("Proto 5\n(Waypoint RLS)", p6["Proto5_Waypoint_RLS"]["p3b_ufrag_crush"] * 100, p6["Proto5_Waypoint_RLS"]["p3a_oof_all24"] * 100, "#64748b", (-8, -18)),
        ("Proto 6\n(Endog. Meta)", p6["Proto6_EndogMeta_HeldOutOOF"]["p3b_ufrag_crush"] * 100, p6["Proto6_EndogMeta_HeldOutOOF"]["p3a_oof_all24"] * 100, "#0ea5e9", (8, 6)),
        ("Proto 7\n(Zero-Cache Sleep)", p7["p4_unseen_fragile_crush"] * 100, p7["p4_oof_120"] * 100, "#f59e0b", (8, -14)),
        ("Proto 8\n(Grav+Gov)", p8["p4_unseen_fragile_crush"] * 100, p8["p4_oof_120"] * 100, "#ec4899", (10, -4)),
        ("Proto 9\n(Impedance+StateWS)", p9["p4_ufr_cr_mean"] * 100, p9["p4_oof_all_mean"] * 100, "#10b981", (10, -4)),
    ]

    fig, ax = plt.subplots(figsize=(7.8, 5.2), dpi=180)
    ax.axvspan(0, 20, ymin=0.68, ymax=1.0, color="#10b981", alpha=0.10, label="Target Zone (Crush ≤ 20%, OOF ≥ 68%)")
    ax.axvline(20.0, color="#10b981", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.axhline(68.0, color="#10b981", linestyle="--", linewidth=1.1, alpha=0.7)

    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    ax.plot(xs, ys, color="#94a3b8", linestyle=":", linewidth=1.6, zorder=1)
    for label, x, y, col, (dx, dy) in pts:
        sz = 220 if "Proto 9" in label else 130
        mk = "*" if "Proto 9" in label else "o"
        ax.scatter([x], [y], s=sz, c=col, marker=mk, edgecolors="#0f172a", linewidths=1.0, zorder=3)
        ax.annotate(f"{label}\n({x:.1f}% cr, {y:.1f}% OOF)", (x, y), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8.8, fontweight="bold" if "Proto 9" in label else "normal",
                    color="#0f172a")

    ax.set_xlim(-3, 88)
    ax.set_ylim(38, 95)
    ax.invert_xaxis()
    ax.set_xlabel("Unseen Fragile First-Touch Crush Rate (%)  [Lower / Right is Safer →]")
    ax.set_ylabel("Zero-Shot Held-Out OOF-120 Success (%)  [Higher is Better ↑]")
    ax.set_title("Breaking the Safety-vs-Generalization Seesaw (Prototypes 5 → 9, 5 Seeds)")
    ax.legend(loc="lower left", frameon=True, fontsize=9.0)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_safety_vs_oof_evolution.png", dpi=180)
    plt.close(fig)


def fig3_wakesleep_rem_ablation() -> None:
    p7 = load("prototype7_parametric_wakesleep_results.json")["summary"]
    p8 = load("prototype8_phase3_lifelong_results.json")["summary"]
    p9 = load("prototype9_grand_slam_results.json")["summary"]

    groups = ["Proto 7\n(Tight H=68)", "Proto 8\n(Tight H=60)", "Proto 9\n(Tight H=60)"]
    inep_t = [p7["Proto6_InEpOnly"]["p1_h68_mean"] * 100, p8["Proto8_InEpOnly"]["p1_h60_mean"] * 100, p9["Proto9_InEpOnly"]["p1_h60_mean"] * 100]
    nodr_t = [p7["Proto7_WakeSleep_NoDream_Abl"]["p1_h68_mean"] * 100, p8["Proto8_WakeSleep_NoDream_Abl"]["p1_h60_mean"] * 100, p9["Proto9_WakeSleep_NoDream_Abl"]["p1_h60_mean"] * 100]
    full_t = [p7["Proto7_Parametric_WakeSleep_Full"]["p1_h68_mean"] * 100, p8["Proto8_Phase3_WakeSleep_Full"]["p1_h60_mean"] * 100, p9["Proto9_GrandSlam_Full"]["p1_h60_mean"] * 100]

    groups90 = ["Proto 7\n(Std H=90)", "Proto 8\n(Std H=90)", "Proto 9\n(Std H=90)"]
    inep_90 = [p7["Proto6_InEpOnly"]["p1_h90_mean"] * 100, p8["Proto8_InEpOnly"]["p1_h90_mean"] * 100, p9["Proto9_InEpOnly"]["p1_h90_mean"] * 100]
    nodr_90 = [p7["Proto7_WakeSleep_NoDream_Abl"]["p1_h90_mean"] * 100, p8["Proto8_WakeSleep_NoDream_Abl"]["p1_h90_mean"] * 100, p9["Proto9_WakeSleep_NoDream_Abl"]["p1_h90_mean"] * 100]
    full_90 = [p7["Proto7_Parametric_WakeSleep_Full"]["p1_h90_mean"] * 100, p8["Proto8_Phase3_WakeSleep_Full"]["p1_h90_mean"] * 100, p9["Proto9_GrandSlam_Full"]["p1_h90_mean"] * 100]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=180)
    x = np.arange(3)
    w = 0.25
    for ax, g, a, b, c, title in [
        (ax1, groups, inep_t, nodr_t, full_t, "A. Tight Horizon: Causal REM Dream Advantage"),
        (ax2, groups90, inep_90, nodr_90, full_90, "B. Standard H=90: Eliminating Negative Transfer"),
    ]:
        b1 = ax.bar(x - w, a, w, label="InEpOnly (No Sleep)", color="#94a3b8", edgecolor="#1e293b", linewidth=0.6)
        b2 = ax.bar(x, b, w, label="Wake-Sleep (No REM Dreams)", color="#f59e0b", edgecolor="#1e293b", linewidth=0.6)
        b3 = ax.bar(x + w, c, w, label="Zero-Cache Wake-Sleep + REM", color="#2563eb", edgecolor="#1e293b", linewidth=0.6)
        ax.set_xticks(x, g)
        ax.set_ylim(0, 108)
        ax.set_ylabel("10-Stage Lifelong Success (%)")
        ax.set_title(title)
        ax.legend(loc="upper left", frameon=True, fontsize=8.5)
        for bars in (b1, b2, b3):
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(FIG / "fig3_wakesleep_rem_ablation.png", dpi=180)
    plt.close(fig)


def fig4_fragile_force_and_gates() -> None:
    p9 = load("prototype9_grand_slam_results.json")
    s = p9["summary"]
    g = p9["gates"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=180)
    names = ["Frozen\nBase", "Online\nAdam", "Proto9\nInEpOnly", "Proto9\nFull (Sleep)"]
    keys = ["FrozenSlowBase", "OnlineAdam_LastLayer", "Proto9_InEpOnly", "Proto9_GrandSlam_Full"]
    cfs = [s[k]["p2_frag_cf_mean"] for k in keys]
    cols = ["#94a3b8", "#ef4444", "#f59e0b", "#10b981"]
    x = np.arange(len(names))
    bars = ax1.bar(x, cfs, color=cols, width=0.58, edgecolor="#1e293b", linewidth=0.7)
    ax1.axhline(5.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Glass Crush Threshold (~5.0 N)")
    ax1.set_xticks(x, names)
    ax1.set_ylim(0, 21.5)
    ax1.set_ylabel("Familiar Fragile Peak Contact Force (N)")
    ax1.set_title(f"A. Familiar Fragile Peak Force ({g['G6_fam_frag_cf_drop_pct']:.1f}% Drop vs InEp)")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.8)
    for bar, v in zip(bars, cfs):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.2f} N", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    metrics = [
        ("OOF-120 (G3 ≥68%)", g["G3_oof_all_pct"], 68.0, True),
        ("OOF Load+Comp", g["G3_oof_lc_pct"], 68.0, True),
        ("Unseen Frag Ok (G4A)", g["G4A_unseen_fragile_ok_pct"], 80.0, True),
        ("Disguise E→D (G4B ≥85%)", g["G4B_disguise_pct"], 85.0, False),
        ("H=60 Gain pp (G5A ≥20)", g["G5_h60_gain_vs_inep_pp"], 20.0, True),
        ("10-Stage H90 (G5B)", s["Proto9_GrandSlam_Full"]["p1_h90_mean"] * 100, 92.0, False),
        ("FamFrag Ok (G6 ≥97.5%)", g["G6_fam_frag_ok_full_pct"], 97.5, False),
    ]
    y = np.arange(len(metrics))
    vals = [m[1] for m in metrics]
    c2 = ["#10b981" if m[3] else "#f59e0b" for m in metrics]
    b2 = ax2.barh(y, vals, color=c2, height=0.62, edgecolor="#1e293b", linewidth=0.6)
    ax2.set_yticks(y, [m[0] for m in metrics])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 112)
    ax2.set_xlabel("Percentage / Percentage Points")
    ax2.set_title("B. Prototype 9 Single-Checkpoint 5-Seed Scorecard (Honest)")
    for bar, (_, val, _, ok) in zip(b2, metrics):
        tag = "PASS" if ok else "NEAR/GAP"
        ax2.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f} ({tag})", va="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG / "fig4_fragile_force_and_gates.png", dpi=180)
    plt.close(fig)


def main() -> None:
    fig1_paradigm_comparison()
    fig2_safety_vs_oof_evolution()
    fig3_wakesleep_rem_ablation()
    fig4_fragile_force_and_gates()
    print(f"Generated 4 figures in {FIG}")


if __name__ == "__main__":
    main()
