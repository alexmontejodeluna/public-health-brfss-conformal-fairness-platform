"""Offline tests for UCI #891 warehouse assertions, ascertainment paradox & sample slice."""

from __future__ import annotations

import csv
import json

from brfss_fairness_ai.config import METRICS_PATH, SAMPLE_SLICE_PATH


def test_sql_assertions_all_pass() -> None:
    assertions = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["sql_assertions"]
    assert len(assertions) == 8
    assert all(a["passed"] for a in assertions)


def test_ascertainment_and_profile_audit() -> None:
    ds = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["dataset"]
    assert ds["total_raw_rows"] == 253680
    assert ds["synthetic_rows"] == 0
    assert ds["split_counts"]["profile_overlap_pairs"] == 0
    assert ds["duplicate_profile_rows"] >= 25000
    assert ds["conflicting_profiles"] >= 1500
    assert ds["ascertainment"]["insured_prevalence_pct"] > ds["ascertainment"]["uninsured_prevalence_pct"]


def test_sample_slice_integrity() -> None:
    assert SAMPLE_SLICE_PATH.exists()
    with SAMPLE_SLICE_PATH.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 60
    assert sum(int(r["diabetes_binary"]) for r in rows) == 30
