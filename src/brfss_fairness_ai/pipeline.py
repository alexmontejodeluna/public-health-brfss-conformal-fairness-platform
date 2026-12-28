"""End-to-end reproducible pipeline for Repo #100 (UCI #891 CDC BRFSS)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from brfss_fairness_ai.config import (
    ASSETS_DIR,
    AUTHOR,
    BENCHMARK_CSV_PATH,
    DOSSIER_PATH,
    LEDGER_PATH,
    METRICS_PATH,
    PLATFORM_NAME,
    SAMPLE_RESPONDENT_PATH,
    SERVING_MODEL_PATH,
    STUDIO_PATH,
    VERSION,
)
from brfss_fairness_ai.data.loader import load_and_build_warehouse
from brfss_fairness_ai.evaluation.benchmark import run_benchmark
from brfss_fairness_ai.evaluation.economics import evaluate_economics
from brfss_fairness_ai.evaluation.explain import evaluate_explainability
from brfss_fairness_ai.evaluation.fairness import evaluate_fairness
from brfss_fairness_ai.governance.dossier import build_dossier
from brfss_fairness_ai.governance.ledger import AuditLedger, verify_ledger
from brfss_fairness_ai.reporting.charts import generate_all_charts
from brfss_fairness_ai.web.studio_builder import build_studio_html


def _save_benchmark_csv(metrics: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "roc_auc", "pr_auc", "ece", "brier"])
        for name, v in metrics["benchmark"]["models"].items():
            w.writerow([name, v["roc_auc"], v["pr_auc"], v["ece"], v["brier"]])


def run_all_pipeline() -> dict[str, Any]:
    ds = load_and_build_warehouse(export_slice=True)
    bundle = run_benchmark(ds)

    fairness = evaluate_fairness(
        y_cal=ds.y[ds.idx_cal],
        p_clean_gbt_cal=bundle.p_clean_gbt_cal,
        inc_cal=ds.income_band[ds.idx_cal],
        edu_cal=ds.edu_band[ds.idx_cal],
        sex_cal=ds.sex_label[ds.idx_cal],
        y_te=ds.y[ds.idx_test],
        p_clean_irls_te=bundle.p_clean_irls_te,
        p_full_irls_te=bundle.p_full_irls_te,
        p_clean_gbt_te=bundle.p_clean_gbt_te,
        p_full_gbt_te=bundle.p_full_gbt_te,
        inc_te=ds.income_band[ds.idx_test],
        edu_te=ds.edu_band[ds.idx_test],
        sex_te=ds.sex_label[ds.idx_test],
        age_te=ds.age_band[ds.idx_test],
        thr=0.20,
    )

    in0_m, in1_m = bundle.mondrian_conf.predict_sets(bundle.p_clean_gbt_te)
    economics = evaluate_economics(
        y_te=ds.y[ds.idx_test],
        p_rule=bundle.p_rule_te,
        p_irls=bundle.p_clean_irls_te,
        p_gbt=bundle.p_clean_gbt_te,
        in0_m=in0_m,
        in1_m=in1_m,
    )
    explain = evaluate_explainability(ds, bundle)

    ledger = AuditLedger(LEDGER_PATH, reset=True)
    try:
        ledger.append("INGEST", "uci891_raw_csv", {"rows": ds.audit["total_raw_rows"], "sha256": ds.raw_sha256})
        ledger.append("AUDIT", "profile_duplicates", {"unique": ds.audit["unique_21feat_profiles"], "dups": ds.audit["duplicate_profile_rows"], "conflicts": ds.audit["conflicting_profiles"]})
        ledger.append("AUDIT", "ascertainment_paradox", ds.audit["ascertainment"])
        for a in ds.sql_assertions:
            ledger.append("SQL_ASSERT", a["name"], a)
        for mname, mv in bundle.metrics["models"].items():
            ledger.append("MODEL", mname, mv)
        ledger.append("LEAK_CHECK", "profile_overlap", bundle.metrics["duplicate_leak_check"])
        for k, v in bundle.metrics["cv_5fold_grouped"].items():
            ledger.append("CV_5FOLD", k, v)
        ledger.append("SHIFT", "access_barrier", bundle.metrics["access_barrier_shift"])
        ledger.append("CONFORMAL", "marginal_95", bundle.metrics["conformal_95_marginal"])
        ledger.append("CONFORMAL", "mondrian_95", bundle.metrics["conformal_95_mondrian"])
        for ax_name, ax in fairness["axes"].items():
            ledger.append("FAIRNESS", f"{ax_name}_clean_vs_full", {"clean_dfpr": ax["clean_16_irls_global"]["delta_fpr_pp"], "full_dfpr": ax["full_21_irls_global"]["delta_fpr_pp"], "mitigated_dfpr": ax["clean_16_gbt_equal_fpr"]["delta_fpr_pp"], "verdict": ax["clean_16_gbt_equal_fpr"]["verdict"]})
        for pname, pv in economics["policies"].items():
            ledger.append("ECONOMICS", pname, pv)
        for feat in explain["permutation_ranking"][:10]:
            ledger.append("EXPLAIN_FEATURE", feat["feature"], feat)
        ledger.append("CASE_STUDY", explain["case_study"]["respondent_id"], {"gbt_prob": explain["case_study"]["gbt_prob"], "set": explain["case_study"]["mondrian_95_set"]})
        ledger.append("ARTIFACT", "dossier_md", {"path": "results/brfss_public_health_dossier.md"})
        ledger.append("ARTIFACT", "studio_html", {"path": "docs/index.html"})
    finally:
        ledger.close()

    ledger_status = verify_ledger(LEDGER_PATH)

    cs = explain["case_study"]
    SAMPLE_RESPONDENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_RESPONDENT_PATH.write_text(
        json.dumps({"respondent_id": cs["respondent_id"], "features": cs["clean_feature_values"]}, indent=2),
        encoding="utf-8",
    )
    cs_clean = {k: v for k, v in cs.items() if k != "clean_feature_values"}
    explain_clean = {"base_roc": explain["base_roc"], "permutation_ranking": explain["permutation_ranking"], "case_study": cs_clean}

    serving_model = {
        "platform": PLATFORM_NAME,
        "version": VERSION,
        "clean_features": ds.clean_features,
        "clean_irls": {
            "mean": [round(float(x), 6) for x in bundle.clean_irls.scaler.mean_],
            "std": [round(float(x), 6) for x in bundle.clean_irls.scaler.std_],
            "weights": [round(float(x), 6) for x in bundle.clean_irls.weights_],
            "platt_a": round(float(bundle.clean_irls_platt.a_), 6),
            "platt_b": round(float(bundle.clean_irls_platt.b_), 6),
        },
        "mondrian_95": {
            "q0": round(float(bundle.mondrian_conf.q0_), 6),
            "q1": round(float(bundle.mondrian_conf.q1_), 6),
        },
    }
    SERVING_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    SERVING_MODEL_PATH.write_text(json.dumps(serving_model), encoding="utf-8")

    chart_names = generate_all_charts(ds=ds, bundle=bundle, fairness=fairness, economics=economics, explain=explain_clean, out_dir=ASSETS_DIR)

    metrics = {
        "platform": PLATFORM_NAME,
        "version": VERSION,
        "author": AUTHOR,
        "disclaimer": "EDUCATIONAL PUBLIC-HEALTH BENCHMARK ONLY — NOT MEDICAL ADVICE OR DIAGNOSIS.",
        "dataset": ds.audit,
        "sql_assertions": ds.sql_assertions,
        "benchmark": bundle.metrics,
        "fairness": fairness,
        "economics": economics,
        "explainability": explain_clean,
        "charts": chart_names,
        "ledger": ledger_status,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    _save_benchmark_csv(metrics, BENCHMARK_CSV_PATH)
    build_dossier(metrics, DOSSIER_PATH)
    build_studio_html(metrics, serving_model, STUDIO_PATH)
    return metrics
