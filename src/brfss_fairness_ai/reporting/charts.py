"""Generate 3 publication-grade 4-panel Matplotlib PNGs (180 dpi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from brfss_fairness_ai.config import AUTHOR

NAVY = "#0F172A"
SLATE = "#475569"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
RED = "#DC2626"
PURPLE = "#7C3AED"
LIGHT_BG = "#F8FAFC"
GRID = "#E2E8F0"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors=NAVY, labelsize=8.3)


def _chart_1_fairness_and_ascertainment(ds: Any, fairness: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180, facecolor="white")
    fig.suptitle(
        "UCI #891 CDC BRFSS (253,680 Adults): Ascertainment Paradox, Proxy Trap & Annex III Fairness",
        fontsize=13.2,
        fontweight="bold",
        color=NAVY,
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        f"Educational Public-Health Benchmark ONLY (NOT medical advice) · 0 synthetic rows · {AUTHOR}",
        ha="center",
        fontsize=9,
        color=SLATE,
    )

    asc = ds.audit["ascertainment"]
    # Panel A: Ascertainment Paradox
    ax = axes[0, 0]
    _style_ax(ax)
    lbls = ["Uninsured\n(AnyHealth=0)", "Insured\n(AnyHealth=1)", "No Cost\nBarrier", "Cost Barrier\n(NoDocCost=1)", "High Income\n(7–8)", "Low Income\n(1–3)"]
    vals = [asc["uninsured_prevalence_pct"], asc["insured_prevalence_pct"], asc["cost_barrier_no_pct"], asc["cost_barrier_yes_pct"], asc["high_income_pct"], asc["low_income_pct"]]
    cols = [AMBER, BLUE, TEAL, RED, "#64748B", PURPLE]
    xs = np.arange(len(lbls))
    bars = ax.bar(xs, vals, width=0.58, color=cols, zorder=3)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, color=NAVY, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.24)
    ax.set_xticks(xs)
    ax.set_xticklabels(lbls, fontsize=7.2)
    ax.set_ylabel("Self-Reported Diagnosed Diabetes (%)", fontsize=8.8, color=NAVY)
    ax.set_title("A. Healthcare Ascertainment & Income Gradient", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel B: Clean-16 vs Full-21 Proxy Trap
    ax = axes[0, 1]
    _style_ax(ax)
    inc_ax = fairness["axes"]["income_band"]
    edu_ax = fairness["axes"]["education_band"]
    cats = ["Income ΔFPR\n(IRLS)", "Education ΔFPR\n(IRLS)", "Income ΔFPR\n(GBT)", "Education ΔFPR\n(GBT)"]
    c_vals = [inc_ax["clean_16_irls_global"]["delta_fpr_pp"], edu_ax["clean_16_irls_global"]["delta_fpr_pp"], inc_ax["clean_16_gbt_global"]["delta_fpr_pp"], edu_ax["clean_16_gbt_global"]["delta_fpr_pp"]]
    f_vals = [inc_ax["full_21_irls_global"]["delta_fpr_pp"], edu_ax["full_21_irls_global"]["delta_fpr_pp"], inc_ax["full_21_gbt_global"]["delta_fpr_pp"], edu_ax["full_21_gbt_global"]["delta_fpr_pp"]]
    xb = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(xb - w / 2, c_vals, width=w, color=TEAL, label="Clean-16 (excl. socio)", zorder=3)
    b2 = ax.bar(xb + w / 2, f_vals, width=w, color=RED, label="Full-21 (tiny ROC gain)", zorder=3)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.4, color=NAVY, fontweight="bold")
    ax.set_ylim(0, max(max(c_vals), max(f_vals)) * 1.25)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("FPR Gap ΔFPR (pp @ thr=0.20)", fontsize=8.8, color=NAVY)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6, loc="upper right")
    ax.set_title("B. Socioeconomic Proxy Trap (Clean-16 vs Full-21)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel C: 3-Axis Fairness Before vs After Equal-FPR Mitigation
    ax = axes[1, 0]
    _style_ax(ax)
    ax_keys = ["income_band", "education_band", "sex"]
    ax_lbls = ["Income Band\n(Low/Mid/High)", "Education Band\n(HS/College)", "Sex\n(Female/Male)"]
    xc = np.arange(3)
    bef = [fairness["axes"][k]["clean_16_gbt_global"]["delta_fpr_pp"] for k in ax_keys]
    aft = [fairness["axes"][k]["clean_16_gbt_equal_fpr"]["delta_fpr_pp"] for k in ax_keys]
    b1 = ax.bar(xc - w / 2, bef, width=w, color=AMBER, label="Global thr=0.20", zorder=3)
    b2 = ax.bar(xc + w / 2, aft, width=w, color=BLUE, label="Equal-FPR Mitigated", zorder=3)
    ax.axhline(5.0, color=RED, linestyle="--", linewidth=1.2, zorder=4, label="5 pp PASS Cap")
    for b in list(b1) + list(b2):
        h = b.get_height()
        if 3.2 <= h <= 6.8:
            ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f} pp", ha="center", va="bottom", fontsize=7.3, color=NAVY, fontweight="bold")
        else:
            ax.text(b.get_x() + b.get_width() / 2, h + 0.7, f"{h:.1f} pp", ha="center", va="bottom", fontsize=7.3, color=NAVY, fontweight="bold")
    ax.set_ylim(0, max(bef) * 1.28)
    ax.set_xticks(xc)
    ax.set_xticklabels(ax_lbls, fontsize=8.3)
    ax.set_ylabel("FPR Gap ΔFPR (pp)", fontsize=8.8, color=NAVY)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6, loc="upper right")
    ax.set_title("C. EU AI Act Annex III Equal-FPR Mitigation", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel D: Survey Profile Duplication & Conflicting-Label Audit
    ax = axes[1, 1]
    ax.set_facecolor("white")
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    d_lbls = ["Total Adults\n(BRFSS)", "Unique 21-Feat\nProfiles", "Duplicate\nProfile Rows", "Conflicting-Label\nRows (y=0 & y=1)"][::-1]
    d_vals = [ds.audit["total_raw_rows"] / 1000, ds.audit["unique_21feat_profiles"] / 1000, ds.audit["duplicate_profile_rows"] / 1000, ds.audit["conflicting_rows"] / 1000][::-1]
    d_cols = [RED, AMBER, TEAL, NAVY]
    yd = np.arange(len(d_lbls))
    bars = ax.barh(yd, d_vals, height=0.58, color=d_cols, zorder=3)
    xmax = max(d_vals) * 1.26
    notes = [
        f"{ds.audit['conflicting_rows']:,} ({ds.audit['conflicting_rate_pct']}%, floor {ds.audit['empirical_bayes_error_floor_pct']}%)",
        f"{ds.audit['duplicate_profile_rows']:,} ({ds.audit['duplicate_profile_rate_pct']}%)",
        f"{ds.audit['unique_21feat_profiles']:,}",
        f"{ds.audit['total_raw_rows']:,}",
    ]
    for b, nt in zip(bars, notes):
        ax.text(b.get_width() + xmax * 0.015, b.get_y() + b.get_height() / 2, nt, va="center", fontsize=7.6, color=NAVY, fontweight="bold")
    ax.set_xlim(0, xmax)
    ax.set_yticks(yd)
    ax.set_yticklabels(d_lbls, fontsize=8.1)
    ax.set_xlabel("Respondents / Rows (thousands)", fontsize=8.8, color=NAVY)
    ax.set_title("D. Discrete Survey-Profile Audit (0% Overlap Split)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    plt.subplots_adjust(left=0.065, right=0.975, top=0.88, bottom=0.095, wspace=0.28, hspace=0.36)
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)


def _chart_2_conformal_and_shift(bundle: Any, economics: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180, facecolor="white")
    fig.suptitle(
        "Conformal 95% Screening, Access-Barrier Calibration Shift & Illustrative Public-Health Cost",
        fontsize=13.2,
        fontweight="bold",
        color=NAVY,
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        f"Profile-grouped test set (0% overlap) · Illustrative simulation tariffs (NOT real healthcare pricing) · {AUTHOR}",
        ha="center",
        fontsize=9,
        color=SLATE,
    )

    m_mar = bundle.metrics["conformal_95_marginal"]
    m_mon = bundle.metrics["conformal_95_mondrian"]
    # Panel A: Marginal vs Mondrian 95%
    ax = axes[0, 0]
    _style_ax(ax)
    cats = ["y=0 (No Diab.)\nCoverage", "y=1 (Diabetes)\nCoverage", "Ambiguous\nNurse HITL"]
    xc = np.arange(3)
    w = 0.34
    b1 = ax.bar(xc - w / 2, [m_mar["coverage_y0_pct"], m_mar["coverage_y1_pct"], m_mar["hitl_nurse_pct"]], width=w, color="#94A3B8", label="Marginal 95%", zorder=3)
    b2 = ax.bar(xc + w / 2, [m_mon["coverage_y0_pct"], m_mon["coverage_y1_pct"], m_mon["hitl_nurse_pct"]], width=w, color=BLUE, label="Mondrian 95%", zorder=3)
    ax.axhline(95.0, color=RED, linestyle="--", linewidth=1.2, zorder=4, label="Target 95%")
    for b in list(b1) + list(b2):
        h = b.get_height()
        if 91.5 <= h <= 98.5:
            ax.text(b.get_x() + b.get_width() / 2, h - 4.8, f"{h:.1f}%", ha="center", va="top", fontsize=7.5, color="white" if b.get_facecolor()[2] > 0.7 else NAVY, fontweight="bold", zorder=5)
        else:
            ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold", zorder=5)
    ax.set_ylim(0, 126)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.4)
    ax.set_ylabel("Percentage (%)", fontsize=8.8, color=NAVY)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6, loc="upper right")
    ax.set_title("A. Marginal vs Mondrian 95% (Minority Rescue)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel B: Access-Barrier Shift ECE
    ax = axes[0, 1]
    _style_ax(ax)
    sh = bundle.metrics["access_barrier_shift"]
    slbls = ["Raw GBT\n(Uninsured/Cost)", "Local Platt\n(n_cal=2,000)"]
    sece = [sh["raw_ece"] * 100.0, sh["local_platt_ece"] * 100.0]
    bars = ax.bar([0, 1], sece, width=0.48, color=[AMBER, TEAL], zorder=3)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.12, f"{h:.2f}% ECE", ha="center", va="bottom", fontsize=8.5, color=NAVY, fontweight="bold")
    ax.set_ylim(0, max(sece) * 1.38)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(slbls, fontsize=8.6)
    ax.set_ylabel("Expected Calibration Error (%)", fontsize=8.8, color=NAVY)
    ax.set_title(f"B. Access-Barrier Shift (ECE −{sh['ece_reduction_pct']:.1f}%, ROC {sh['roc_auc']:.3f})", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel C: Model Benchmark ROC & PR
    ax = axes[1, 0]
    _style_ax(ax)
    ms = bundle.metrics["models"]
    m_keys = ["bmi_bp_rule", "clean_16_irls_platt", "full_21_irls_platt", "clean_16_gbt_platt", "clean_16_gbt_pava"]
    m_lbls = ["BMI+BP\nRule", "Clean-16\nIRLS", "Full-21\nIRLS", "Clean-16\nGBT+Platt", "Clean-16\nGBT+PAVA"]
    xm = np.arange(len(m_keys))
    rocs = [ms[k]["roc_auc"] for k in m_keys]
    prs = [ms[k]["pr_auc"] for k in m_keys]
    b1 = ax.bar(xm - w / 2, rocs, width=w, color=BLUE, label="ROC-AUC", zorder=3)
    b2 = ax.bar(xm + w / 2, prs, width=w, color=PURPLE, label="PR-AUC", zorder=3)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=6.5, color=NAVY, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(xm)
    ax.set_xticklabels(m_lbls, fontsize=7.6)
    ax.set_ylabel("Score", fontsize=8.8, color=NAVY)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6, loc="upper left")
    ax.set_title("C. Zero-Overlap Benchmark (ROC-AUC & PR-AUC)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel D: Illustrative Public-Health Screening Cost
    ax = axes[1, 1]
    ax.set_facecolor("white")
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    order_p = [
        ("screen_none", "Screen None"),
        ("gbt_050", "GBT @ 0.50"),
        ("bmi_bp_rule", "BMI+BP Rule"),
        ("screen_all", "Screen All"),
        ("irls_bayes_pstar", "IRLS Bayes p*"),
        ("gbt_bayes_pstar", "GBT Bayes p*"),
        ("gbt_mondrian95_hitl", "Mondrian 95%+Nurse"),
    ][::-1]
    pols = economics["policies"]
    yp = np.arange(len(order_p))
    costs = [pols[k]["cost_per_1k_eur"] / 1000.0 for k, _ in order_p]
    pcols = [TEAL if k == "gbt_mondrian95_hitl" else (BLUE if "bayes" in k else "#64748B") for k, _ in order_p]
    bars = ax.barh(yp, costs, height=0.60, color=pcols, zorder=3)
    xmax = max(costs) * 1.32
    for b, (k, _) in zip(bars, order_p):
        v = b.get_width()
        rec = pols[k]["recall_pct"]
        ax.text(v + xmax * 0.015, b.get_y() + b.get_height() / 2, f"€{v:,.1f}k ({rec:.0f}%)", va="center", fontsize=7.2, color=NAVY, fontweight="bold")
    ax.set_xlim(0, xmax)
    ax.set_yticks(yp)
    ax.set_yticklabels([lbl for _, lbl in order_p], fontsize=8)
    ax.set_xlabel("Illustrative Cost (€k / 1,000 adults)", fontsize=8.8, color=NAVY)
    ax.set_title("D. Illustrative Screening Cost (NOT real pricing)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    plt.subplots_adjust(left=0.065, right=0.975, top=0.88, bottom=0.095, wspace=0.28, hspace=0.36)
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)


def _chart_3_explain_and_case(fairness: dict[str, Any], explain: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180, facecolor="white")
    fig.suptitle(
        "Clinical/Lifestyle Drivers, Equal-FPR Trade-Offs, Age Strata & Held-Out Rescue Case",
        fontsize=13.2,
        fontweight="bold",
        color=NAVY,
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        f"Clean-16 model (excludes Sex, Income, Education, Healthcare) · Educational ONLY · {AUTHOR}",
        ha="center",
        fontsize=9,
        color=SLATE,
    )

    # Panel A: Top-10 Permutation Importance
    ax = axes[0, 0]
    ax.set_facecolor("white")
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    top10 = explain["permutation_ranking"][:10][::-1]
    yf = np.arange(len(top10))
    vals = [d["roc_drop"] for d in top10]
    bars = ax.barh(yf, vals, height=0.62, color=BLUE, zorder=3)
    xmax = max(vals) * 1.28
    for b in bars:
        v = b.get_width()
        ax.text(v + xmax * 0.015, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.3, color=NAVY, fontweight="bold")
    ax.set_xlim(0, xmax)
    ax.set_yticks(yf)
    ax.set_yticklabels([d["feature"] for d in top10], fontsize=8)
    ax.set_xlabel("Permutation ΔROC Drop", fontsize=8.8, color=NAVY)
    ax.set_title("A. Top-10 Clean Clinical/Lifestyle Drivers", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel B: Income Band Equal-FPR Trade-Off (FPR & TPR)
    ax = axes[0, 1]
    _style_ax(ax)
    inc_g = fairness["axes"]["income_band"]["clean_16_gbt_global"]["groups"]
    inc_m = fairness["axes"]["income_band"]["clean_16_gbt_equal_fpr"]["groups"]
    xi = np.arange(len(inc_g))
    w = 0.20
    ax.bar(xi - 1.5 * w, [r["fpr_pct"] for r in inc_g], width=w, color=AMBER, label="FPR Global", zorder=3)
    ax.bar(xi - 0.5 * w, [r["fpr_pct"] for r in inc_m], width=w, color=BLUE, label="FPR Eq-FPR", zorder=3)
    ax.bar(xi + 0.5 * w, [r["tpr_pct"] for r in inc_g], width=w, color="#94A3B8", label="TPR Global", zorder=3)
    ax.bar(xi + 1.5 * w, [r["tpr_pct"] for r in inc_m], width=w, color=TEAL, label="TPR Eq-FPR", zorder=3)
    ax.set_ylim(0, 102)
    ax.set_xticks(xi)
    ax.set_xticklabels([r["group"] for r in inc_g], fontsize=8.5)
    ax.set_ylabel("Rate (%)", fontsize=8.8, color=NAVY)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.2, loc="upper right", ncol=2)
    ax.set_title("B. Income Band FPR vs TPR Trade-Off", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel C: Age Band Prevalence & Recall
    ax = axes[1, 0]
    _style_ax(ax)
    ag = fairness["age_band_descriptive"]["groups"]
    xa = np.arange(len(ag))
    wa = 0.34
    b1 = ax.bar(xa - wa / 2, [r["prevalence_pct"] for r in ag], width=wa, color=PURPLE, label="Prevalence (%)", zorder=3)
    b2 = ax.bar(xa + wa / 2, [r["tpr_pct"] for r in ag], width=wa, color=TEAL, label="TPR @ thr=0.20 (%)", zorder=3)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_xticks(xa)
    ax.set_xticklabels([r["group"] for r in ag], fontsize=9)
    ax.set_ylabel("Percentage (%)", fontsize=8.8, color=NAVY)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6, loc="upper left")
    ax.set_title("C. Prevalence & Recall Across Age Bands", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    # Panel D: Case Study Card
    ax = axes[1, 1]
    ax.axis("off")
    cs = explain["case_study"]
    card = (
        f"CASE STUDY: {cs['respondent_id']}  (Educational ONLY)\n"
        f"────────────────────────────────────────────────\n"
        f"Strata: Age {cs['age_band']} · {cs['sex_label']} · {cs['income_band']}\n"
        f"Education: {cs['edu_band']} · Access Barrier: {cs['access_barrier']}\n"
        f"Observed Survey Label:      Diabetes_binary = {cs['true_diabetes_binary']}\n"
        f"────────────────────────────────────────────────\n"
        f"Clean-16 GBT+Platt Prob:    {cs['gbt_prob']:.4f}\n"
        f"Clean-16 IRLS+Platt Prob:   {cs['irls_prob']:.4f}\n"
        f"Naive 0.50 Cutoff:          {cs['naive_050_decision']}  (MISSED!)\n"
        f"Mondrian 95% Conformal Set: {cs['mondrian_95_set']}\n"
        f"────────────────────────────────────────────────\n"
        f"Top IRLS Log-Odds Drivers:"
    )
    for c in cs["top_contributions"][:4]:
        s = "+" if c["log_odds_delta"] >= 0 else ""
        card += f"\n  • {c['feature']:22s} ({c['value']:5.1f})  {s}{c['log_odds_delta']:.3f}"
    ax.text(
        0.04,
        0.92,
        card,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        family="monospace",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.65", facecolor=LIGHT_BG, edgecolor="#CBD5E1", linewidth=1.2),
    )
    ax.set_title("D. Real Held-Out Mondrian 95% Rescue Case", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    plt.subplots_adjust(left=0.125, right=0.975, top=0.88, bottom=0.095, wspace=0.28, hspace=0.35)
    fig.savefig(out_path, dpi=180, facecolor="white")
    plt.close(fig)


def generate_all_charts(ds: Any, bundle: Any, fairness: dict[str, Any], economics: dict[str, Any], explain: dict[str, Any], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = ["brfss_fairness_and_ascertainment.png", "brfss_conformal_and_shift.png", "brfss_explain_and_case.png"]
    _chart_1_fairness_and_ascertainment(ds, fairness, out_dir / names[0])
    _chart_2_conformal_and_shift(bundle, economics, out_dir / names[1])
    _chart_3_explain_and_case(fairness, explain, out_dir / names[2])
    return names
