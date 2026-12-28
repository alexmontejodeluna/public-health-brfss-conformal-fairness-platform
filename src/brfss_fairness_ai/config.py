"""Central configuration constants for brfss_fairness_ai."""

from pathlib import Path

AUTHOR = "Alejandro Montejo de Luna"
VERSION = "1.0.0"
PLATFORM_NAME = "public-health-brfss-conformal-fairness-platform"
SEED = 2026

UCI_CSV_URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
EXPECTED_RAW_SHA256 = "9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964"
DATASET_CITATION = (
    "Centers for Disease Control and Prevention (CDC). Behavioral Risk Factor Surveillance System "
    "(BRFSS) — Diabetes Health Indicators Dataset. UCI Machine Learning Repository #891. "
    "https://doi.org/10.24432/C53919 (US Federal Public Domain / CDC). "
    "Reference: Burrows et al. (2017), MMWR 66(43)."
)

ALL_FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

SOCIO_PROTECTED_COLS = ["Sex", "Income", "Education", "AnyHealthcare", "NoDocbcCost"]
CLEAN_FEATURES = [c for c in ALL_FEATURES if c not in SOCIO_PROTECTED_COLS]

# Illustrative public-health preventive screening economics (NOT real healthcare pricing).
# Skip true diabetic: €950 undiagnosed complication cost.
# HbA1c lab test (TP or FP): €18.
# Telehealth / nurse pre-screen for conformal ambiguous {0,1} set: €6.
# Bayes break-even: screen when p * 950 >= 18 <=> p >= 18 / 950 = 0.01895.
MISSED_DIAB_EUR = 950.0
HBA1C_TEST_EUR = 18.0
NURSE_PRESCREEN_EUR = 6.0
BAYES_P_STAR = HBA1C_TEST_EUR / MISSED_DIAB_EUR

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_CSV_PATH = DATA_RAW_DIR / "cdc_brfss_891.csv"
RESULTS_DIR = REPO_ROOT / "results"
WAREHOUSE_PATH = RESULTS_DIR / "warehouse.sqlite"
LEDGER_PATH = RESULTS_DIR / "audit_ledger.sqlite"
METRICS_PATH = RESULTS_DIR / "metrics.json"
SERVING_MODEL_PATH = RESULTS_DIR / "serving_model.json"
BENCHMARK_CSV_PATH = RESULTS_DIR / "brfss_benchmark.csv"
DOSSIER_PATH = RESULTS_DIR / "brfss_public_health_dossier.md"
ASSETS_DIR = REPO_ROOT / "assets"
DOCS_DIR = REPO_ROOT / "docs"
STUDIO_PATH = DOCS_DIR / "index.html"
EXAMPLES_DIR = REPO_ROOT / "examples"
SAMPLE_SLICE_PATH = EXAMPLES_DIR / "sample_uci891_slice.csv"
SAMPLE_RESPONDENT_PATH = EXAMPLES_DIR / "sample_respondent.json"
