"""15-endpoint FastAPI service for brfss_fairness_ai."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from brfss_fairness_ai.config import (
    AUTHOR,
    DOSSIER_PATH,
    LEDGER_PATH,
    METRICS_PATH,
    PLATFORM_NAME,
    SERVING_MODEL_PATH,
    VERSION,
)
from brfss_fairness_ai.governance.ledger import verify_ledger
from brfss_fairness_ai.models.logistic import logit, sigmoid

app = FastAPI(
    title="Public Health BRFSS Conformal & Fairness Platform",
    version=VERSION,
    description="Educational UCI #891 CDC BRFSS epidemiology & EU AI Act Annex III API (NOT medical advice).",
)


def _load_metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=503, detail="metrics.json missing; run brfss-ops run-all")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _load_serving() -> dict[str, Any]:
    if not SERVING_MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="serving_model.json missing; run brfss-ops run-all")
    return json.loads(SERVING_MODEL_PATH.read_text(encoding="utf-8"))


class RespondentScoreRequest(BaseModel):
    respondent_id: str = Field(default="EDUCATIONAL_SAMPLE")
    features: dict[str, float] = Field(default_factory=dict)


def score_respondent_payload(req: RespondentScoreRequest, serving: dict[str, Any] | None = None) -> dict[str, Any]:
    sm = serving if serving is not None else _load_serving()
    fnames: list[str] = sm["clean_features"]
    ic = sm["clean_irls"]
    missing = [n for n in fnames if n not in req.features]
    x = np.array([float(req.features.get(n, ic["mean"][i])) for i, n in enumerate(fnames)], dtype=np.float64)
    z = (x - np.array(ic["mean"])) / np.array(ic["std"])
    w = np.array(ic["weights"])
    p_raw = sigmoid(np.array([w[0] + z @ w[1:]]))[0]
    p_cal = float(sigmoid(np.array([ic["platt_a"] * logit(np.array([p_raw]))[0] + ic["platt_b"]]))[0])
    q0 = float(sm["mondrian_95"]["q0"])
    q1 = float(sm["mondrian_95"]["q1"])
    in0 = p_cal <= q0
    in1 = (1.0 - p_cal) <= q1
    cset = (["No_Diabetes"] if in0 else []) + (["Diabetes"] if in1 else [])
    action = "ESCALATE_TO_NURSE_PRESCREEN" if (in0 and in1) or ((not in0) and (not in1)) else ("PRIORITY_HBA1C_SCREEN" if in1 else "LOW_RISK_ROUTINE")
    return {
        "respondent_id": req.respondent_id,
        "educational_only_not_medical_advice": True,
        "irls_platt_prob": round(p_cal, 4),
        "mondrian_95_set": cset,
        "screening_action": action,
        "missing_features_imputed_mean": len(missing),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "platform": PLATFORM_NAME, "version": VERSION, "author": AUTHOR, "medical_advice": False}


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    return _load_metrics()


@app.get("/audit/warehouse")
def audit_warehouse() -> dict[str, Any]:
    m = _load_metrics()
    return {"sql_assertions": m["sql_assertions"], "split_counts": m["dataset"]["split_counts"], "total_raw_rows": m["dataset"]["total_raw_rows"]}


@app.get("/audit/ascertainment")
def audit_ascertainment() -> dict[str, Any]:
    ds = _load_metrics()["dataset"]
    return {"ascertainment": ds["ascertainment"], "duplicate_profile_rows": ds["duplicate_profile_rows"], "conflicting_profiles": ds["conflicting_profiles"]}


@app.get("/benchmark/models")
def benchmark_models() -> dict[str, Any]:
    return _load_metrics()["benchmark"]["models"]


@app.get("/benchmark/leak")
def benchmark_leak() -> dict[str, Any]:
    return _load_metrics()["benchmark"]["duplicate_leak_check"]


@app.get("/benchmark/cv")
def benchmark_cv() -> dict[str, Any]:
    return _load_metrics()["benchmark"]["cv_5fold_grouped"]


@app.get("/benchmark/shift")
def benchmark_shift() -> dict[str, Any]:
    return _load_metrics()["benchmark"]["access_barrier_shift"]


@app.get("/conformal")
def get_conformal() -> dict[str, Any]:
    b = _load_metrics()["benchmark"]
    return {"marginal_95": b["conformal_95_marginal"], "mondrian_95": b["conformal_95_mondrian"]}


@app.get("/fairness")
def get_fairness() -> dict[str, Any]:
    return _load_metrics()["fairness"]


@app.get("/economics")
def get_economics() -> dict[str, Any]:
    return _load_metrics()["economics"]


@app.get("/explain")
def get_explain() -> dict[str, Any]:
    return _load_metrics()["explainability"]


@app.get("/ledger/verify")
def get_ledger_verify() -> dict[str, Any]:
    return verify_ledger(LEDGER_PATH)


@app.get("/dossier.md", response_class=PlainTextResponse)
def get_dossier() -> str:
    if not DOSSIER_PATH.exists():
        raise HTTPException(status_code=404, detail="dossier missing")
    return DOSSIER_PATH.read_text(encoding="utf-8")


@app.post("/predict/respondent")
def predict_respondent(req: RespondentScoreRequest) -> dict[str, Any]:
    return score_respondent_payload(req)
