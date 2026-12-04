"""
Every setting the project depends on lives here, so a reviewer can see every
assumption in one file — and change one without hunting through the code.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
# The dataset is the ULB / Worldline credit card fraud dataset published on
# Kaggle (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
# At ~100 MB it is too large to commit, so it is downloaded on first run and
# checked against a known SHA-256 so every run uses byte-identical data.
DATA_URL = (
    "https://raw.githubusercontent.com/nsethi31/"
    "Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
)
DATA_SHA256 = "33a178be65174943a07d1736acf5898f6c8e1fa80950dbbe598c17eda968ec59"
RAW_CSV = ROOT / "data" / "raw" / "creditcard.csv"

TARGET = "Class"
TIME_COL = "Time"
AMOUNT_COL = "Amount"

# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
# Chronological split: train on the earliest transactions, tune on the next
# block, report on the latest. This is how the model would actually be used —
# trained on the past, scoring the future.
TRAIN_FRAC = 0.60
VALID_FRAC = 0.20  # test gets the remaining 0.20

# ---------------------------------------------------------------------------
# Business cost assumptions (used to pick the alert threshold)
# ---------------------------------------------------------------------------
# A missed fraud costs the bank the transaction amount.
# A false alarm costs a fixed amount: an analyst review plus customer friction.
# $5 is an assumption, not a measured figure — it's stated in the README and
# the threshold sweep shows how the choice moves if it changes.
FALSE_ALARM_COST = 5.0

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
N_BOOTSTRAP = 1000

# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
REPORTS_DIR = ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
