"""Permutation feature importance and deterministic held-out rescue case study."""

from __future__ import annotations

from typing import Any

import numpy as np

from brfss_fairness_ai.config import SEED
from brfss_fairness_ai.data.loader import BrfssDataset
from brfss_fairness_ai.evaluation.benchmark import BrfssBundle
from brfss_fairness_ai.models.logistic import roc_auc_score


def evaluate_explainability(ds: BrfssDataset, bundle: BrfssBundle) -> dict[str, Any]:
    Xc_te = ds.X_clean[ds.idx_test]
    y_te = ds.y[ds.idx_test]
    base_roc = roc_auc_score(y_te, bundle.p_clean_gbt_te)

    rng = np.random.default_rng(SEED)
    perm_drops: list[dict[str, Any]] = []
    for j, name in enumerate(ds.clean_features):
        Xp = Xc_te.copy()
        Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
        p_raw = bundle.clean_gbt.predict_proba(Xp)
        p_cal = bundle.clean_gbt_platt.transform(p_raw)
        perm_drops.append({"feature": name, "roc_drop": round(float(base_roc - roc_auc_score(y_te, p_cal)), 5)})
    perm_drops.sort(key=lambda d: -d["roc_drop"])

    # Select a real y=1 adult missed by naive 0.50 cutoff, rescued by Mondrian 95%
    in0_m, in1_m = bundle.mondrian_conf.predict_sets(bundle.p_clean_gbt_te)
    cands = np.flatnonzero((y_te == 1) & (bundle.p_clean_gbt_te < 0.50) & in0_m & in1_m)
    if len(cands) == 0:
        cands = np.flatnonzero((y_te == 1) & in0_m & in1_m)
    local_i = int(cands[np.argmin(np.abs(bundle.p_clean_gbt_te[cands] - 0.30))])
    gi = int(ds.idx_test[local_i])

    z = bundle.clean_irls.scaler.transform(ds.X_clean[gi : gi + 1])[0]
    w_f = bundle.clean_irls.weights_[1:]
    contribs = z * w_f
    top_j = np.argsort(-np.abs(contribs))[:6]
    top_contribs = [
        {"feature": ds.clean_features[int(j)], "value": round(float(ds.X_clean[gi, int(j)]), 2), "log_odds_delta": round(float(contribs[int(j)]), 4)}
        for j in top_j
    ]

    cs = {
        "respondent_id": f"BRF-{gi+1:06d}",
        "income_band": str(ds.income_band[gi]),
        "edu_band": str(ds.edu_band[gi]),
        "sex_label": str(ds.sex_label[gi]),
        "age_band": str(ds.age_band[gi]),
        "access_barrier": int(ds.access_barrier[gi]),
        "true_diabetes_binary": int(ds.y[gi]),
        "gbt_prob": round(float(bundle.p_clean_gbt_te[local_i]), 4),
        "irls_prob": round(float(bundle.p_clean_irls_te[local_i]), 4),
        "naive_050_decision": "Diabetes" if bundle.p_clean_gbt_te[local_i] >= 0.50 else "No_Diabetes",
        "mondrian_95_set": (["No_Diabetes"] if in0_m[local_i] else []) + (["Diabetes"] if in1_m[local_i] else []),
        "top_contributions": top_contribs,
        "clean_feature_values": {n: round(float(ds.X_clean[gi, j]), 4) for j, n in enumerate(ds.clean_features)},
    }

    return {"base_roc": round(base_roc, 4), "permutation_ranking": perm_drops[:12], "case_study": cs}
