"""Illustrative public-health preventive screening economics (NOT real healthcare pricing)."""

from __future__ import annotations

from typing import Any

import numpy as np

from brfss_fairness_ai.config import (
    BAYES_P_STAR,
    HBA1C_TEST_EUR,
    MISSED_DIAB_EUR,
    NURSE_PRESCREEN_EUR,
)


def evaluate_economics(
    y_te: np.ndarray,
    p_rule: np.ndarray,
    p_irls: np.ndarray,
    p_gbt: np.ndarray,
    in0_m: np.ndarray,
    in1_m: np.ndarray,
) -> dict[str, Any]:
    n = int(len(y_te))
    n_pos = int(y_te.sum())

    def _cost(name: str, screen_mask: np.ndarray, nurse_mask: np.ndarray | None = None) -> dict[str, Any]:
        nm = np.zeros(n, dtype=bool) if nurse_mask is None else nurse_mask
        eff_lab = screen_mask & (~nm)
        # Explicitly disclosed assumption: nurse telehealth pre-screen resolves ambiguous {0,1} sets accurately.
        missed_fn = int(((y_te == 1) & (~eff_lab) & (~nm)).sum())
        lab_tests = int(eff_lab.sum())
        nurse_runs = int(nm.sum())
        tot = missed_fn * MISSED_DIAB_EUR + lab_tests * HBA1C_TEST_EUR + nurse_runs * NURSE_PRESCREEN_EUR
        rec = 100.0 * (n_pos - missed_fn) / max(n_pos, 1)
        return {
            "policy": name,
            "hba1c_tests": lab_tests,
            "nurse_prescreens": nurse_runs,
            "missed_fn": missed_fn,
            "recall_pct": round(rec, 2),
            "total_cost_eur": round(float(tot), 2),
            "cost_per_1k_eur": round(float(tot * 1000.0 / n), 2),
        }

    ambig = (in0_m & in1_m) | ((~in0_m) & (~in1_m))
    auto_pos = (~in0_m) & in1_m

    policies = {
        "screen_none": _cost("screen_none", np.zeros(n, dtype=bool)),
        "screen_all": _cost("screen_all", np.ones(n, dtype=bool)),
        "bmi_bp_rule": _cost("bmi_bp_rule", p_rule >= 0.25),
        "gbt_050": _cost("gbt_050", p_gbt >= 0.50),
        "irls_bayes_pstar": _cost("irls_bayes_pstar", p_irls >= BAYES_P_STAR),
        "gbt_bayes_pstar": _cost("gbt_bayes_pstar", p_gbt >= BAYES_P_STAR),
        "gbt_mondrian95_hitl": _cost("gbt_mondrian95_hitl", auto_pos, nurse_mask=ambig),
    }
    return {
        "disclaimer": (
            "Tarifas ilustrativas de simulación de salud pública (€950 complicación no detectada, €18 prueba HbA1c, "
            "€6 pre-cribado enfermería/telemedicina conformal); NO son costes sanitarios reales. "
            "Mondrian+HITL asume resolución precisa de los conjuntos ambiguos {0,1} en el pre-cribado."
        ),
        "assumptions": {
            "test_adults": n,
            "test_positives": n_pos,
            "missed_diab_eur": MISSED_DIAB_EUR,
            "hba1c_test_eur": HBA1C_TEST_EUR,
            "nurse_prescreen_eur": NURSE_PRESCREEN_EUR,
            "bayes_p_star": round(BAYES_P_STAR, 5),
        },
        "policies": policies,
    }
