"""Offline integration tests for 15-endpoint FastAPI and brfss-ops CLI."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from brfss_fairness_ai.api.app import app
from brfss_fairness_ai.cli.main import main as cli_main
from brfss_fairness_ai.config import SAMPLE_RESPONDENT_PATH


def test_fastapi_get_endpoints() -> None:
    c = TestClient(app)
    for path in (
        "/health",
        "/metrics",
        "/audit/warehouse",
        "/audit/ascertainment",
        "/benchmark/models",
        "/benchmark/leak",
        "/benchmark/cv",
        "/benchmark/shift",
        "/conformal",
        "/fairness",
        "/economics",
        "/explain",
        "/ledger/verify",
        "/dossier.md",
    ):
        r = c.get(path)
        assert r.status_code == 200, f"{path} -> {r.status_code}"
    assert c.get("/health").json()["medical_advice"] is False


def test_fastapi_predict_respondent() -> None:
    c = TestClient(app)
    payload = json.loads(SAMPLE_RESPONDENT_PATH.read_text(encoding="utf-8"))
    r = c.post("/predict/respondent", json=payload)
    assert r.status_code == 200
    d = r.json()
    assert d["educational_only_not_medical_advice"] is True
    assert d["missing_features_imputed_mean"] == 0


def test_cli_verify_and_score(capsys) -> None:
    assert cli_main(["verify-saved"]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True
    assert cli_main(["score", str(SAMPLE_RESPONDENT_PATH)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "screening_action" in out
