"""
Reproduce version 1's evaluation, then fix it, so the difference is measured
rather than asserted.

Version 1 oversampled the fraud rows *before* splitting into train and test.
Oversampling copies each fraud row hundreds of times, so after a random split
almost every test fraud row has an identical twin in training. The model just
has to recognise rows it has already memorised — and the score shows it.

This module runs the same logistic regression two ways:
1. Leaky:  oversample -> random split  (version 1's method)
2. Honest: split by time -> oversample/weight training rows only
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

from fraud import config
from fraud.models import TimeFeatures
from fraud.split import time_split, xy


def _lr():
    return make_pipeline(
        TimeFeatures(), StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=config.RANDOM_STATE),
    )


def leaky_auprc(df: pd.DataFrame) -> float:
    majority = df[df[config.TARGET] == 0]
    minority = df[df[config.TARGET] == 1]
    upsampled = resample(minority, replace=True, n_samples=len(majority), random_state=config.RANDOM_STATE)
    balanced = pd.concat([majority, upsampled])
    X, y = xy(balanced)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=config.RANDOM_STATE)
    model = _lr().fit(X_tr, y_tr)
    return float(average_precision_score(y_te, model.predict_proba(X_te)[:, 1]))


def overlap_share(df: pd.DataFrame) -> float:
    """Share of fraud rows in the leaky test set that also appear in its training set."""
    majority = df[df[config.TARGET] == 0]
    minority = df[df[config.TARGET] == 1].assign(_row=lambda d: d.index)
    upsampled = resample(minority, replace=True, n_samples=len(majority), random_state=config.RANDOM_STATE)
    balanced = pd.concat([majority.assign(_row=majority.index), upsampled])
    tr, te = train_test_split(balanced, test_size=0.2, random_state=config.RANDOM_STATE)
    te_fraud = te[te[config.TARGET] == 1]
    return float(te_fraud["_row"].isin(set(tr["_row"])).mean())


def honest_auprc(df: pd.DataFrame) -> float:
    train, _, test = time_split(df)
    X_tr, y_tr = xy(train)
    X_te, y_te = xy(test)
    model = _lr().fit(X_tr, y_tr)
    return float(average_precision_score(y_te, model.predict_proba(X_te)[:, 1]))


def run(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([
        {"method": "Version 1: oversample, then random split", "auprc": leaky_auprc(df)},
        {"method": "Version 2: time split, model trained on past only", "auprc": honest_auprc(df)},
    ]).assign(test_fraud_rows_seen_in_training=[overlap_share(df), 0.0])
