"""3-Axis EU AI Act Annex III Fairness Audit: Clean-16 vs Full-21 & Equal-FPR Mitigation."""

from __future__ import annotations

from typing import Any

import numpy as np


def _axis_metrics(y_true: np.ndarray, probs: np.ndarray, groups: np.ndarray, thr: float = 0.20) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for g in sorted(set(str(x) for x in groups)):
        m = groups == g
        yt = y_true[m]
        yp = probs[m] >= thr
        fpr = float(yp[yt == 0].mean()) * 100.0 if np.any(yt == 0) else 0.0
        tpr = float(yp[yt == 1].mean()) * 100.0 if np.any(yt == 1) else 0.0
        sel = float(yp.mean()) * 100.0
        rows.append(
            {
                "group": g,
                "n": int(m.sum()),
                "prevalence_pct": round(float(yt.mean()) * 100.0, 2),
                "selection_pct": round(sel, 2),
                "fpr_pct": round(fpr, 2),
                "tpr_pct": round(tpr, 2),
            }
        )
    dfpr = max(r["fpr_pct"] for r in rows) - min(r["fpr_pct"] for r in rows)
    dtpr = max(r["tpr_pct"] for r in rows) - min(r["tpr_pct"] for r in rows)
    verdict = "PASS" if dfpr <= 5.0 else ("REVIEW_REQUIRED" if dfpr <= 10.0 else "FAIL")
    return {"groups": rows, "delta_fpr_pp": round(dfpr, 2), "delta_tpr_pp": round(dtpr, 2), "verdict": verdict}


def _equal_fpr_mitigate(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    g_cal: np.ndarray,
    y_te: np.ndarray,
    p_te: np.ndarray,
    g_te: np.ndarray,
    target_fpr: float,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for g in sorted(set(str(x) for x in g_te)):
        mc0 = (g_cal == g) & (y_cal == 0)
        thr_g = float(np.quantile(p_cal[mc0], 1.0 - target_fpr)) if np.any(mc0) else 0.20
        mt = g_te == g
        yt = y_te[mt]
        yp = p_te[mt] >= thr_g
        fpr = float(yp[yt == 0].mean()) * 100.0 if np.any(yt == 0) else 0.0
        tpr = float(yp[yt == 1].mean()) * 100.0 if np.any(yt == 1) else 0.0
        rows.append(
            {
                "group": g,
                "n": int(mt.sum()),
                "group_threshold": round(thr_g, 4),
                "fpr_pct": round(fpr, 2),
                "tpr_pct": round(tpr, 2),
            }
        )
    dfpr = max(r["fpr_pct"] for r in rows) - min(r["fpr_pct"] for r in rows)
    dtpr = max(r["tpr_pct"] for r in rows) - min(r["tpr_pct"] for r in rows)
    verdict = "PASS" if dfpr <= 5.0 else ("REVIEW_REQUIRED" if dfpr <= 10.0 else "FAIL")
    return {
        "target_fpr_pct": round(target_fpr * 100.0, 2),
        "groups": rows,
        "delta_fpr_pp": round(dfpr, 2),
        "delta_tpr_pp": round(dtpr, 2),
        "verdict": verdict,
    }


def evaluate_fairness(
    y_cal: np.ndarray,
    p_clean_gbt_cal: np.ndarray,
    inc_cal: np.ndarray,
    edu_cal: np.ndarray,
    sex_cal: np.ndarray,
    y_te: np.ndarray,
    p_clean_irls_te: np.ndarray,
    p_full_irls_te: np.ndarray,
    p_clean_gbt_te: np.ndarray,
    p_full_gbt_te: np.ndarray,
    inc_te: np.ndarray,
    edu_te: np.ndarray,
    sex_te: np.ndarray,
    age_te: np.ndarray,
    thr: float = 0.20,
) -> dict[str, Any]:
    global_fpr = float((p_clean_gbt_cal[y_cal == 0] >= thr).mean())

    axes = {
        "income_band": (inc_cal, inc_te),
        "education_band": (edu_cal, edu_te),
        "sex": (sex_cal, sex_te),
    }
    audit_axes: dict[str, Any] = {}
    for name, (gc, gt) in axes.items():
        audit_axes[name] = {
            "clean_16_irls_global": _axis_metrics(y_te, p_clean_irls_te, gt, thr),
            "full_21_irls_global": _axis_metrics(y_te, p_full_irls_te, gt, thr),
            "clean_16_gbt_global": _axis_metrics(y_te, p_clean_gbt_te, gt, thr),
            "full_21_gbt_global": _axis_metrics(y_te, p_full_gbt_te, gt, thr),
            "clean_16_gbt_equal_fpr": _equal_fpr_mitigate(y_cal, p_clean_gbt_cal, gc, y_te, p_clean_gbt_te, gt, global_fpr),
        }

    age_desc = _axis_metrics(y_te, p_clean_gbt_te, age_te, thr)
    return {
        "note": "Auditoría educativa EU AI Act Anexo III (NO asesoramiento médico). Threshold global de referencia = 0.20.",
        "threshold": thr,
        "axes": audit_axes,
        "age_band_descriptive": age_desc,
    }
