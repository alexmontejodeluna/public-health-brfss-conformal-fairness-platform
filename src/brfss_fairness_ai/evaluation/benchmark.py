"""Benchmark: Clean-16 vs Full-21 proxy trap, duplicate leak, 5-fold CV, shift & conformal 95%."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from brfss_fairness_ai.config import SEED
from brfss_fairness_ai.data.loader import BrfssDataset
from brfss_fairness_ai.models.conformal import BinaryConformalScreener
from brfss_fairness_ai.models.gbt import HistGBTClassifier
from brfss_fairness_ai.models.logistic import (
    IRLSLogistic,
    PAVACalibrator,
    PlattCalibrator,
    binary_brier,
    binary_ece,
    pr_auc_score,
    roc_auc_score,
)


@dataclass
class BrfssBundle:
    metrics: dict[str, Any]
    clean_irls: IRLSLogistic
    clean_irls_platt: PlattCalibrator
    full_irls: IRLSLogistic
    full_irls_platt: PlattCalibrator
    clean_gbt: HistGBTClassifier
    clean_gbt_platt: PlattCalibrator
    clean_gbt_pava: PAVACalibrator
    full_gbt: HistGBTClassifier
    full_gbt_platt: PlattCalibrator
    marginal_conf: BinaryConformalScreener
    mondrian_conf: BinaryConformalScreener
    p_clean_irls_te: np.ndarray
    p_full_irls_te: np.ndarray
    p_clean_gbt_te: np.ndarray
    p_clean_gbt_pava_te: np.ndarray
    p_full_gbt_te: np.ndarray
    p_rule_te: np.ndarray
    p_clean_gbt_cal: np.ndarray


def _eval_cls(y_true: np.ndarray, probs: np.ndarray, raw_probs: np.ndarray | None = None) -> dict[str, float]:
    out = {
        "roc_auc": round(roc_auc_score(y_true, probs), 4),
        "pr_auc": round(pr_auc_score(y_true, probs), 4),
        "ece": round(binary_ece(y_true, probs), 4),
        "brier": round(binary_brier(y_true, probs), 4),
    }
    if raw_probs is not None:
        out["ece_raw"] = round(binary_ece(y_true, raw_probs), 4)
    return out


def run_benchmark(ds: BrfssDataset) -> BrfssBundle:
    Xc_tr, Xc_cal, Xc_te = ds.X_clean[ds.idx_train], ds.X_clean[ds.idx_cal], ds.X_clean[ds.idx_test]
    Xf_tr, Xf_cal, Xf_te = ds.X_full[ds.idx_train], ds.X_full[ds.idx_cal], ds.X_full[ds.idx_test]
    y_tr, y_cal, y_te = ds.y[ds.idx_train], ds.y[ds.idx_cal], ds.y[ds.idx_test]

    # Clinical rule: HighBP == 1 & BMI >= 30
    bp_j = ds.clean_features.index("HighBP")
    bmi_j = ds.clean_features.index("BMI")
    p_rule_te = ((Xc_te[:, bp_j] >= 1.0) & (Xc_te[:, bmi_j] >= 30.0)).astype(np.float64) * 0.45 + 0.05

    # Clean-16 IRLS + Platt
    clean_irls = IRLSLogistic(lam=20.0).fit(Xc_tr, y_tr)
    ci_raw_cal = clean_irls.predict_proba(Xc_cal)
    ci_raw_te = clean_irls.predict_proba(Xc_te)
    clean_irls_platt = PlattCalibrator().fit(ci_raw_cal, y_cal)
    p_ci_te = clean_irls_platt.transform(ci_raw_te)

    # Full-21 IRLS + Platt (includes socioeconomic/access vars)
    full_irls = IRLSLogistic(lam=20.0).fit(Xf_tr, y_tr)
    fi_raw_cal = full_irls.predict_proba(Xf_cal)
    fi_raw_te = full_irls.predict_proba(Xf_te)
    full_irls_platt = PlattCalibrator().fit(fi_raw_cal, y_cal)
    p_fi_te = full_irls_platt.transform(fi_raw_te)

    # Clean-16 HistGBT + Platt & PAVA
    clean_gbt = HistGBTClassifier(n_trees=80, lr=0.10, max_depth=3, min_leaf=100, lam=10.0, n_bins=24).fit(Xc_tr, y_tr)
    cg_raw_cal = clean_gbt.predict_proba(Xc_cal)
    cg_raw_te = clean_gbt.predict_proba(Xc_te)
    clean_gbt_platt = PlattCalibrator().fit(cg_raw_cal, y_cal)
    p_cg_cal = clean_gbt_platt.transform(cg_raw_cal)
    p_cg_te = clean_gbt_platt.transform(cg_raw_te)

    clean_gbt_pava = PAVACalibrator(n_bins=80).fit(cg_raw_cal, y_cal)
    p_cg_pava_te = clean_gbt_pava.transform(cg_raw_te)

    # Full-21 HistGBT + Platt
    full_gbt = HistGBTClassifier(n_trees=80, lr=0.10, max_depth=3, min_leaf=100, lam=10.0, n_bins=24).fit(Xf_tr, y_tr)
    fg_raw_cal = full_gbt.predict_proba(Xf_cal)
    fg_raw_te = full_gbt.predict_proba(Xf_te)
    full_gbt_platt = PlattCalibrator().fit(fg_raw_cal, y_cal)
    p_fg_te = full_gbt_platt.transform(fg_raw_te)

    # Duplicate-profile leakage check (raw random row 80/20 vs profile-grouped)
    rng = np.random.default_rng(SEED)
    perm_r = rng.permutation(len(ds.y))
    cut_r = int(0.80 * len(ds.y))
    tr_pids = set(ds.profile_ids[perm_r[:cut_r]].tolist())
    te_r = perm_r[cut_r:]
    raw_overlap_pct = 100.0 * sum(1 for i in te_r if int(ds.profile_ids[i]) in tr_pids) / len(te_r)
    m_raw = IRLSLogistic(lam=20.0).fit(ds.X_clean[perm_r[:cut_r]], ds.y[perm_r[:cut_r]])
    p_raw = m_raw.predict_proba(ds.X_clean[te_r])

    # 5-Fold Profile-Grouped CV (clean-16 IRLS vs GBT)
    n_uniq = int(ds.profile_ids.max()) + 1
    perm_p = rng.permutation(n_uniq)
    pid_fold = np.empty(n_uniq, dtype=np.int8)
    for k in range(5):
        pid_fold[perm_p[k::5]] = k
    row_fold = pid_fold[ds.profile_ids]
    cv_irls_roc, cv_irls_pr, cv_gbt_roc, cv_gbt_pr = [], [], [], []
    for k in range(5):
        va_m = row_fold == k
        tr_m = ~va_m
        mi = IRLSLogistic(lam=20.0).fit(ds.X_clean[tr_m], ds.y[tr_m])
        pi = mi.predict_proba(ds.X_clean[va_m])
        mg = HistGBTClassifier(n_trees=60, lr=0.10, max_depth=3, min_leaf=120, lam=10.0, n_bins=24).fit(ds.X_clean[tr_m], ds.y[tr_m])
        pg = mg.predict_proba(ds.X_clean[va_m])
        cv_irls_roc.append(roc_auc_score(ds.y[va_m], pi))
        cv_irls_pr.append(pr_auc_score(ds.y[va_m], pi))
        cv_gbt_roc.append(roc_auc_score(ds.y[va_m], pg))
        cv_gbt_pr.append(pr_auc_score(ds.y[va_m], pg))

    # Access-Barrier Domain Shift: Full-Access -> Uninsured / Cost-Barrier
    full_acc_idx = np.flatnonzero(ds.access_barrier == 0)
    bar_idx = np.flatnonzero(ds.access_barrier == 1)
    bar_perm = rng.permutation(bar_idx)
    bar_cal = bar_perm[:2000]
    bar_te = bar_perm[2000:]
    gbt_acc = HistGBTClassifier(n_trees=80, lr=0.10, max_depth=3, min_leaf=100, lam=10.0, n_bins=24).fit(
        ds.X_clean[full_acc_idx], ds.y[full_acc_idx]
    )
    p_bar_cal_raw = gbt_acc.predict_proba(ds.X_clean[bar_cal])
    p_bar_te_raw = gbt_acc.predict_proba(ds.X_clean[bar_te])
    local_platt = PlattCalibrator().fit(p_bar_cal_raw, ds.y[bar_cal])
    p_bar_te_platt = local_platt.transform(p_bar_te_raw)
    ece_raw_sh = binary_ece(ds.y[bar_te], p_bar_te_raw)
    ece_pl_sh = binary_ece(ds.y[bar_te], p_bar_te_platt)
    ece_red = 100.0 * (ece_raw_sh - ece_pl_sh) / max(ece_raw_sh, 1e-8)

    # Conformal 95% (Marginal vs Mondrian) on clean_16_gbt_platt
    marginal_conf = BinaryConformalScreener(alpha=0.05, mondrian=False).fit(p_cg_cal, y_cal)
    mondrian_conf = BinaryConformalScreener(alpha=0.05, mondrian=True).fit(p_cg_cal, y_cal)

    metrics = {
        "models": {
            "bmi_bp_rule": _eval_cls(y_te, p_rule_te),
            "clean_16_irls_platt": _eval_cls(y_te, p_ci_te, ci_raw_te),
            "full_21_irls_platt": _eval_cls(y_te, p_fi_te, fi_raw_te),
            "clean_16_gbt_platt": _eval_cls(y_te, p_cg_te, cg_raw_te),
            "clean_16_gbt_pava": _eval_cls(y_te, p_cg_pava_te, cg_raw_te),
            "full_21_gbt_platt": _eval_cls(y_te, p_fg_te, fg_raw_te),
        },
        "duplicate_leak_check": {
            "raw_random_profile_overlap_pct": round(raw_overlap_pct, 2),
            "raw_random_irls_roc": round(roc_auc_score(ds.y[te_r], p_raw), 4),
            "grouped_clean_irls_roc": round(roc_auc_score(y_te, p_ci_te), 4),
            "profile_grouped_overlap_pct": 0.0,
        },
        "cv_5fold_grouped": {
            "clean_16_irls": {
                "roc_mean": round(float(np.mean(cv_irls_roc)), 4),
                "roc_std": round(float(np.std(cv_irls_roc)), 4),
                "pr_mean": round(float(np.mean(cv_irls_pr)), 4),
                "pr_std": round(float(np.std(cv_irls_pr)), 4),
            },
            "clean_16_gbt": {
                "roc_mean": round(float(np.mean(cv_gbt_roc)), 4),
                "roc_std": round(float(np.std(cv_gbt_roc)), 4),
                "pr_mean": round(float(np.mean(cv_gbt_pr)), 4),
                "pr_std": round(float(np.std(cv_gbt_pr)), 4),
            },
        },
        "access_barrier_shift": {
            "train_full_access_n": int(len(full_acc_idx)),
            "cal_barrier_n": int(len(bar_cal)),
            "test_barrier_n": int(len(bar_te)),
            "train_prevalence_pct": round(float(100.0 * ds.y[full_acc_idx].mean()), 2),
            "test_barrier_prevalence_pct": round(float(100.0 * ds.y[bar_te].mean()), 2),
            "roc_auc": round(roc_auc_score(ds.y[bar_te], p_bar_te_raw), 4),
            "pr_auc": round(pr_auc_score(ds.y[bar_te], p_bar_te_raw), 4),
            "raw_ece": round(ece_raw_sh, 4),
            "local_platt_ece": round(ece_pl_sh, 4),
            "ece_reduction_pct": round(ece_red, 2),
            "raw_mean_pred": round(float(p_bar_te_raw.mean()), 4),
            "local_platt_mean_pred": round(float(p_bar_te_platt.mean()), 4),
        },
        "conformal_95_marginal": marginal_conf.evaluate(p_cg_te, y_te),
        "conformal_95_mondrian": mondrian_conf.evaluate(p_cg_te, y_te),
    }

    return BrfssBundle(
        metrics=metrics,
        clean_irls=clean_irls,
        clean_irls_platt=clean_irls_platt,
        full_irls=full_irls,
        full_irls_platt=full_irls_platt,
        clean_gbt=clean_gbt,
        clean_gbt_platt=clean_gbt_platt,
        clean_gbt_pava=clean_gbt_pava,
        full_gbt=full_gbt,
        full_gbt_platt=full_gbt_platt,
        marginal_conf=marginal_conf,
        mondrian_conf=mondrian_conf,
        p_clean_irls_te=p_ci_te,
        p_full_irls_te=p_fi_te,
        p_clean_gbt_te=p_cg_te,
        p_clean_gbt_pava_te=p_cg_pava_te,
        p_full_gbt_te=p_fg_te,
        p_rule_te=p_rule_te,
        p_clean_gbt_cal=p_cg_cal,
    )
