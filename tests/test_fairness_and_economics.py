"""Offline tests for Equal-FPR mitigation, Mondrian 95% rescue & illustrative economics."""

from __future__ import annotations

import json

from brfss_fairness_ai.config import METRICS_PATH


def test_equal_fpr_reduces_gap() -> None:
    axes = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["fairness"]["axes"]
    for name in ("income_band", "education_band", "sex"):
        bef = axes[name]["clean_16_gbt_global"]["delta_fpr_pp"]
        aft = axes[name]["clean_16_gbt_equal_fpr"]["delta_fpr_pp"]
        assert aft <= bef


def test_mondrian_95_rescues_minority_y1() -> None:
    b = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["benchmark"]
    assert b["conformal_95_mondrian"]["coverage_y1_pct"] > b["conformal_95_marginal"]["coverage_y1_pct"]
    assert b["conformal_95_mondrian"]["coverage_y1_pct"] >= 93.0
    assert b["conformal_95_mondrian"]["empty_set_pct"] == 0.0


def test_illustrative_economics_ordering() -> None:
    pols = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["economics"]["policies"]
    assert pols["gbt_bayes_pstar"]["cost_per_1k_eur"] < pols["gbt_050"]["cost_per_1k_eur"]
    assert pols["gbt_mondrian95_hitl"]["cost_per_1k_eur"] < pols["screen_none"]["cost_per_1k_eur"]
