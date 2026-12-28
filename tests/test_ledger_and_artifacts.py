"""Offline tests verifying SHA-256 ledger, charts, dossier & zero-CDN Studio."""

from __future__ import annotations

import json
import re

from brfss_fairness_ai.config import ASSETS_DIR, DOSSIER_PATH, LEDGER_PATH, METRICS_PATH, STUDIO_PATH
from brfss_fairness_ai.governance.ledger import verify_ledger


def test_audit_ledger_valid() -> None:
    res = verify_ledger(LEDGER_PATH)
    assert res["valid"] is True
    assert res["rows"] >= 45
    assert len(res["head_hash"]) == 64


def test_charts_exist_and_nonempty() -> None:
    for fname in json.loads(METRICS_PATH.read_text(encoding="utf-8"))["charts"]:
        p = ASSETS_DIR / fname
        assert p.exists() and p.stat().st_size > 20_000


def test_studio_offline_and_disclaimer() -> None:
    assert DOSSIER_PATH.exists()
    html = STUDIO_PATH.read_text(encoding="utf-8")
    assert not re.search(r'<(script|link)[^>]+(src|href)=["\']https?://', html, re.IGNORECASE)
    assert "NO consejo médico" in html
    assert "Alejandro Montejo de Luna" in html
