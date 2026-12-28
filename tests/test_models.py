"""Offline unit tests for pure-NumPy IRLS, Platt, PAVA, HistGBT, and conformal screener."""

from __future__ import annotations

import numpy as np

from brfss_fairness_ai.models.conformal import BinaryConformalScreener
from brfss_fairness_ai.models.gbt import HistGBTClassifier
from brfss_fairness_ai.models.logistic import IRLSLogistic, PAVACalibrator, PlattCalibrator, roc_auc_score


def test_irls_and_platt_separate_signal() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 4))
    y = ((1.8 * X[:, 0] - 1.2 * X[:, 1] + rng.normal(scale=0.5, size=300)) > 0.0).astype(int)
    m = IRLSLogistic(lam=2.0).fit(X[:200], y[:200])
    p_cal = m.predict_proba(X[200:])
    pl = PlattCalibrator().fit(p_cal, y[200:])
    assert roc_auc_score(y[200:], pl.transform(p_cal)) > 0.90


def test_pava_monotonic() -> None:
    rng = np.random.default_rng(7)
    p = rng.uniform(0.0, 1.0, size=400)
    y = (p > 0.5).astype(int)
    pava = PAVACalibrator(n_bins=20).fit(p, y)
    grid = np.linspace(0.0, 1.0, 50)
    out = pava.transform(grid)
    assert np.all(np.diff(out) >= -1e-9)


def test_hist_gbt_classifier_fits_nonlinear() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(400, 4))
    y = ((X[:, 0] * X[:, 1]) > 0.0).astype(int)
    g = HistGBTClassifier(n_trees=40, lr=0.15, max_depth=3, min_leaf=15, lam=2.0, n_bins=16).fit(X[:300], y[:300])
    assert roc_auc_score(y[300:], g.predict_proba(X[300:])) > 0.85


def test_binary_conformal_mondrian() -> None:
    p = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    cs = BinaryConformalScreener(alpha=0.10, mondrian=True).fit(p, y)
    ev = cs.evaluate(p, y)
    assert ev["coverage_y1_pct"] >= 90.0
