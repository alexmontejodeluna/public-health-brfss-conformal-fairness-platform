"""Offline tests for benchmark schema, proxy trap, access-barrier shift & 5-fold CV."""

from __future__ import annotations

import json

from brfss_fairness_ai.config import METRICS_PATH


def test_metrics_schema_complete() -> None:
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    for k in ("dataset", "sql_assertions", "benchmark", "fairness", "economics", "explainability", "charts", "ledger"):
        assert k in m
    assert len(m["charts"]) == 3


def test_clean_vs_full_proxy_trap() -> None:
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    ms = m["benchmark"]["models"]
    roc_gain = ms["full_21_irls_platt"]["roc_auc"] - ms["clean_16_irls_platt"]["roc_auc"]
    inc = m["fairness"]["axes"]["income_band"]
    assert roc_gain < 0.01
    assert inc["full_21_irls_global"]["delta_fpr_pp"] > inc["clean_16_irls_global"]["delta_fpr_pp"]


def test_access_barrier_shift_platt_improves_ece() -> None:
    sh = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["benchmark"]["access_barrier_shift"]
    assert sh["roc_auc"] > 0.78
    assert sh["local_platt_ece"] < sh["raw_ece"]


def test_cv_5fold_sanity() -> None:
    cv = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["benchmark"]["cv_5fold_grouped"]
    assert 0.80 <= cv["clean_16_irls"]["roc_mean"] <= 0.88
    assert 0.80 <= cv["clean_16_gbt"]["roc_mean"] <= 0.89
