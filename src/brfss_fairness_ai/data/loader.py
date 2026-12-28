"""Download, SHA-256 verify, audit duplicate profiles & build Medallion SQLite warehouse."""

from __future__ import annotations

import csv
import hashlib
import sqlite3
import ssl
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from brfss_fairness_ai.config import (
    ALL_FEATURES,
    CLEAN_FEATURES,
    DATA_RAW_DIR,
    DATASET_CITATION,
    EXPECTED_RAW_SHA256,
    RAW_CSV_PATH,
    SAMPLE_SLICE_PATH,
    SEED,
    SOCIO_PROTECTED_COLS,
    UCI_CSV_URL,
    WAREHOUSE_PATH,
)


@dataclass
class BrfssDataset:
    all_features: list[str]
    clean_features: list[str]
    clean_idx: list[int]
    X_full: np.ndarray
    X_clean: np.ndarray
    y: np.ndarray
    profile_ids: np.ndarray
    income_band: np.ndarray
    edu_band: np.ndarray
    sex_label: np.ndarray
    age_band: np.ndarray
    access_barrier: np.ndarray
    any_healthcare: np.ndarray
    no_doc_cost: np.ndarray
    idx_train: np.ndarray
    idx_cal: np.ndarray
    idx_test: np.ndarray
    raw_sha256: str
    audit: dict[str, Any]
    sql_assertions: list[dict[str, Any]]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw_csv(csv_path: Path = RAW_CSV_PATH) -> tuple[Path, str]:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        ctx = ssl.create_default_context()
        req = urllib.request.Request(UCI_CSV_URL, headers={"User-Agent": "brfss-fairness-ai/1.0"})
        with urllib.request.urlopen(req, timeout=90, context=ctx) as resp:
            csv_path.write_bytes(resp.read())
    digest = _sha256_file(csv_path)
    if digest != EXPECTED_RAW_SHA256:
        raise ValueError(f"SHA-256 mismatch for UCI #891 CSV: got {digest}, expected {EXPECTED_RAW_SHA256}")
    return csv_path, digest


def load_and_build_warehouse(
    csv_path: Path = RAW_CSV_PATH,
    warehouse_path: Path = WAREHOUSE_PATH,
    export_slice: bool = True,
) -> BrfssDataset:
    cpath, raw_sha256 = ensure_raw_csv(csv_path)
    with cpath.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)

    t_idx = header.index("Diabetes_binary")
    feat_pos = [header.index(c) for c in ALL_FEATURES]
    n = len(rows)
    X_full = np.empty((n, len(ALL_FEATURES)), dtype=np.float32)
    y = np.empty(n, dtype=np.int64)
    for i, r in enumerate(rows):
        y[i] = int(float(r[t_idx]))
        for j, p in enumerate(feat_pos):
            X_full[i, j] = float(r[p])

    col_i = {c: j for j, c in enumerate(ALL_FEATURES)}
    clean_idx = [col_i[c] for c in CLEAN_FEATURES]
    X_clean = X_full[:, clean_idx]

    # Exact 21-feature profile hashing & conflicting-label audit
    profile_map: dict[bytes, int] = {}
    profile_ids = np.empty(n, dtype=np.int64)
    prof_pos = defaultdict(int)
    prof_cnt = defaultdict(int)
    for i in range(n):
        key = X_full[i].tobytes()
        pid = profile_map.get(key)
        if pid is None:
            pid = len(profile_map)
            profile_map[key] = pid
        profile_ids[i] = pid
        prof_cnt[pid] += 1
        prof_pos[pid] += int(y[i])

    n_unique = len(profile_map)
    n_dup_rows = n - n_unique
    conflict_pids = [pid for pid, cnt in prof_cnt.items() if 0 < prof_pos[pid] < cnt]
    n_conflict_profiles = len(conflict_pids)
    n_conflict_rows = sum(prof_cnt[pid] for pid in conflict_pids)
    bayes_floor_err = 100.0 * sum(min(prof_pos[pid], prof_cnt[pid] - prof_pos[pid]) for pid in prof_cnt) / n

    # Stratification / fairness axes
    inc_v = X_full[:, col_i["Income"]]
    edu_v = X_full[:, col_i["Education"]]
    sex_v = X_full[:, col_i["Sex"]]
    age_v = X_full[:, col_i["Age"]]
    ahc_v = X_full[:, col_i["AnyHealthcare"]].astype(np.int64)
    ndc_v = X_full[:, col_i["NoDocbcCost"]].astype(np.int64)

    income_band = np.where(inc_v <= 3, "Low (1-3)", np.where(inc_v <= 6, "Mid (4-6)", "High (7-8)")).astype(object)
    edu_band = np.where(edu_v <= 4, "NoHS-HS (1-4)", "College (5-6)").astype(object)
    sex_label = np.where(sex_v == 0, "Female", "Male").astype(object)
    age_band = np.where(age_v <= 5, "18-44", np.where(age_v <= 9, "45-64", "65+")).astype(object)
    access_barrier = ((ahc_v == 0) | (ndc_v == 1)).astype(np.int64)

    # Profile-grouped 60/20/20 split (ZERO identical survey profile overlap!)
    rng = np.random.default_rng(SEED)
    perm_pid = rng.permutation(n_unique)
    p1 = int(0.60 * n_unique)
    p2 = int(0.80 * n_unique)
    pid_role = np.empty(n_unique, dtype=np.int8)
    pid_role[perm_pid[:p1]] = 0  # train
    pid_role[perm_pid[p1:p2]] = 1  # cal
    pid_role[perm_pid[p2:]] = 2  # test
    row_role = pid_role[profile_ids]
    idx_tr = np.flatnonzero(row_role == 0)
    idx_cal = np.flatnonzero(row_role == 1)
    idx_te = np.flatnonzero(row_role == 2)

    # Build Medallion SQLite warehouse (gitignored; rebuilt by run-all)
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    if warehouse_path.exists():
        warehouse_path.unlink()
    conn = sqlite3.connect(warehouse_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE bronze_brfss_raw (
                row_id INTEGER PRIMARY KEY,
                diabetes_binary INTEGER NOT NULL,
                bmi REAL NOT NULL,
                age_code INTEGER NOT NULL,
                income_code INTEGER NOT NULL,
                education_code INTEGER NOT NULL,
                any_healthcare INTEGER NOT NULL,
                no_doc_cost INTEGER NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE silver_profile_audit (
                profile_id INTEGER PRIMARY KEY,
                row_count INTEGER NOT NULL,
                pos_count INTEGER NOT NULL,
                is_conflicting INTEGER NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE gold_brfss_grouped (
                row_id INTEGER PRIMARY KEY,
                profile_id INTEGER NOT NULL,
                split_role TEXT NOT NULL,
                diabetes_binary INTEGER NOT NULL,
                income_band TEXT NOT NULL,
                edu_band TEXT NOT NULL,
                sex_label TEXT NOT NULL,
                age_band TEXT NOT NULL,
                access_barrier INTEGER NOT NULL
            )
            """
        )
        bmi_j = col_i["BMI"]
        age_j = col_i["Age"]
        inc_j = col_i["Income"]
        edu_j = col_i["Education"]
        cur.executemany(
            "INSERT INTO bronze_brfss_raw VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (i + 1, int(y[i]), float(X_full[i, bmi_j]), int(X_full[i, age_j]), int(X_full[i, inc_j]), int(X_full[i, edu_j]), int(ahc_v[i]), int(ndc_v[i]))
                for i in range(n)
            ],
        )
        cur.executemany(
            "INSERT INTO silver_profile_audit VALUES (?, ?, ?, ?)",
            [
                (int(pid), int(cnt), int(prof_pos[pid]), 1 if 0 < prof_pos[pid] < cnt else 0)
                for pid, cnt in prof_cnt.items()
                if cnt > 1
            ],
        )
        role_names = ("train", "cal", "test")
        cur.executemany(
            "INSERT INTO gold_brfss_grouped VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (i + 1, int(profile_ids[i]), role_names[int(row_role[i])], int(y[i]), str(income_band[i]), str(edu_band[i]), str(sex_label[i]), str(age_band[i]), int(access_barrier[i]))
                for i in range(n)
            ],
        )
        conn.commit()

        def q_scalar(sql: str) -> float:
            return float(cur.execute(sql).fetchone()[0])

        bronze_cnt = int(q_scalar("SELECT COUNT(*) FROM bronze_brfss_raw"))
        bad_bmi = int(q_scalar("SELECT COUNT(*) FROM bronze_brfss_raw WHERE bmi IS NULL OR bmi <= 5 OR bmi > 120"))
        bad_y = int(q_scalar("SELECT COUNT(*) FROM bronze_brfss_raw WHERE diabetes_binary NOT IN (0, 1)"))
        prof_overlap = int(
            q_scalar(
                "SELECT COUNT(*) FROM (SELECT profile_id FROM gold_brfss_grouped GROUP BY profile_id HAVING COUNT(DISTINCT split_role) > 1)"
            )
        )
        dup_audited = int(q_scalar("SELECT COALESCE(SUM(row_count - 1), 0) FROM silver_profile_audit"))
        conf_audited = int(q_scalar("SELECT COUNT(*) FROM silver_profile_audit WHERE is_conflicting = 1"))
        ins_rate = q_scalar("SELECT AVG(diabetes_binary) FROM bronze_brfss_raw WHERE any_healthcare = 1")
        unins_rate = q_scalar("SELECT AVG(diabetes_binary) FROM bronze_brfss_raw WHERE any_healthcare = 0")
        inc_bands = int(q_scalar("SELECT COUNT(DISTINCT income_band) FROM gold_brfss_grouped"))

        sql_assertions = [
            {"name": "bronze_total_253680", "value": bronze_cnt, "passed": bronze_cnt == 253680},
            {"name": "zero_nulls_or_invalid_bmi", "value": bad_bmi, "passed": bad_bmi == 0},
            {"name": "binary_target_valid", "value": bad_y, "passed": bad_y == 0},
            {"name": "zero_profile_overlap_splits", "value": prof_overlap, "passed": prof_overlap == 0},
            {"name": "duplicate_profiles_audited", "value": dup_audited, "passed": dup_audited >= 25000},
            {"name": "conflicting_profiles_audited", "value": conf_audited, "passed": conf_audited >= 1500},
            {"name": "ascertainment_paradox_verified", "value": round(100.0 * (ins_rate - unins_rate), 2), "passed": ins_rate > unins_rate},
            {"name": "all_three_income_bands_populated", "value": inc_bands, "passed": inc_bands == 3},
        ]
    finally:
        conn.close()

    # Export offline balanced slice (60 real rows: 30 y=0, 30 y=1)
    if export_slice:
        SAMPLE_SLICE_PATH.parent.mkdir(parents=True, exist_ok=True)
        rng_s = np.random.default_rng(SEED)
        picked = np.concatenate([
            rng_s.choice(np.flatnonzero(y == 0), size=30, replace=False),
            rng_s.choice(np.flatnonzero(y == 1), size=30, replace=False),
        ])
        with SAMPLE_SLICE_PATH.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["respondent_id", "diabetes_binary", "income_band", "edu_band", "sex_label", "age_band", "access_barrier", *ALL_FEATURES])
            for i in sorted(picked.tolist()):
                w.writerow([
                    f"BRF-{i+1:06d}",
                    int(y[i]),
                    str(income_band[i]),
                    str(edu_band[i]),
                    str(sex_label[i]),
                    str(age_band[i]),
                    int(access_barrier[i]),
                    *[int(X_full[i, j]) if float(X_full[i, j]).is_integer() else float(X_full[i, j]) for j in range(len(ALL_FEATURES))],
                ])

    ascertainment = {
        "insured_prevalence_pct": round(float(100.0 * y[ahc_v == 1].mean()), 2),
        "uninsured_prevalence_pct": round(float(100.0 * y[ahc_v == 0].mean()), 2),
        "insured_n": int((ahc_v == 1).sum()),
        "uninsured_n": int((ahc_v == 0).sum()),
        "cost_barrier_yes_pct": round(float(100.0 * y[ndc_v == 1].mean()), 2),
        "cost_barrier_no_pct": round(float(100.0 * y[ndc_v == 0].mean()), 2),
        "low_income_pct": round(float(100.0 * y[income_band == "Low (1-3)"].mean()), 2),
        "mid_income_pct": round(float(100.0 * y[income_band == "Mid (4-6)"].mean()), 2),
        "high_income_pct": round(float(100.0 * y[income_band == "High (7-8)"].mean()), 2),
    }

    audit = {
        "source": "UCI #891 CDC Diabetes Health Indicators (BRFSS)",
        "source_url": UCI_CSV_URL,
        "citation": DATASET_CITATION,
        "license_note": "US Federal Public Domain / CDC BRFSS",
        "raw_sha256": raw_sha256,
        "total_raw_rows": int(n),
        "synthetic_rows": 0,
        "positive_count": int(y.sum()),
        "positive_rate_pct": round(float(100.0 * y.mean()), 2),
        "n_all_features": int(len(ALL_FEATURES)),
        "n_clean_features": int(len(CLEAN_FEATURES)),
        "excluded_socio_cols": SOCIO_PROTECTED_COLS,
        "unique_21feat_profiles": int(n_unique),
        "duplicate_profile_rows": int(n_dup_rows),
        "duplicate_profile_rate_pct": round(float(100.0 * n_dup_rows / n), 2),
        "conflicting_profiles": int(n_conflict_profiles),
        "conflicting_rows": int(n_conflict_rows),
        "conflicting_rate_pct": round(float(100.0 * n_conflict_rows / n), 2),
        "empirical_bayes_error_floor_pct": round(float(bayes_floor_err), 2),
        "access_barrier_count": int(access_barrier.sum()),
        "access_barrier_rate_pct": round(float(100.0 * access_barrier.mean()), 2),
        "ascertainment": ascertainment,
        "split_counts": {
            "train_rows": int(len(idx_tr)),
            "cal_rows": int(len(idx_cal)),
            "test_rows": int(len(idx_te)),
            "unique_profiles_total": int(n_unique),
            "profile_overlap_pairs": 0,
        },
    }

    return BrfssDataset(
        all_features=ALL_FEATURES,
        clean_features=CLEAN_FEATURES,
        clean_idx=clean_idx,
        X_full=X_full,
        X_clean=X_clean,
        y=y,
        profile_ids=profile_ids,
        income_band=income_band,
        edu_band=edu_band,
        sex_label=sex_label,
        age_band=age_band,
        access_barrier=access_barrier,
        any_healthcare=ahc_v,
        no_doc_cost=ndc_v,
        idx_train=idx_tr,
        idx_cal=idx_cal,
        idx_test=idx_te,
        raw_sha256=raw_sha256,
        audit=audit,
        sql_assertions=sql_assertions,
    )
