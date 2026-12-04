"""
Tests for the properties version 1 got wrong. All run on small synthetic data,
so no download is needed and CI finishes in seconds.
"""

import numpy as np
import pandas as pd
import pytest

from fraud import config
from fraud.data import deduplicate
from fraud.evaluate import error_cost, pick_threshold, summarize, threshold_sweep
from fraud.models import TimeFeatures, build_models
from fraud.split import time_split, xy


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame(rng.normal(size=(n, 4)), columns=["V1", "V2", "V3", "V4"])
    df[config.TIME_COL] = np.sort(rng.uniform(0, 172800, n)).round()
    df[config.AMOUNT_COL] = rng.exponential(80, n).round(2)
    logit = -6 + 2.5 * df["V1"] - 1.5 * df["V2"]
    df[config.TARGET] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


# --- splitting --------------------------------------------------------------

def test_time_split_is_chronological_and_disjoint(toy):
    train, valid, test = time_split(toy.sample(frac=1, random_state=1))  # shuffled input
    assert train[config.TIME_COL].max() <= valid[config.TIME_COL].min()
    assert valid[config.TIME_COL].max() <= test[config.TIME_COL].min()
    assert len(train) + len(valid) + len(test) == len(toy)


def test_time_split_rejects_bad_fractions(toy):
    with pytest.raises(ValueError):
        time_split(toy, train_frac=0.8, valid_frac=0.3)


def test_duplicates_cannot_straddle_train_and_test(toy):
    # Plant exact copies of early rows; after dedup none can leak across splits
    dup = pd.concat([toy, toy.iloc[:200]]).sort_values(config.TIME_COL, kind="stable")
    clean = deduplicate(dup)
    assert len(clean) == len(toy)
    train, _, test = time_split(clean)
    cols = list(clean.columns)
    overlap = train.merge(test, on=cols, how="inner")
    assert overlap.empty


# --- leakage-proof preprocessing --------------------------------------------

def test_scaler_is_fitted_on_training_rows_only(toy):
    train, _, test = time_split(toy)
    X_tr, y_tr = xy(train)
    lr = build_models()["Logistic regression"].fit(X_tr, y_tr)
    means = lr.named_steps["scale"].mean_
    expected = TimeFeatures().transform(X_tr).mean().to_numpy()
    np.testing.assert_allclose(means, expected)


def test_time_features_replace_monotonic_time(toy):
    out = TimeFeatures().transform(toy.drop(columns=[config.TARGET]))
    assert config.TIME_COL not in out.columns
    assert out["hour"].between(0, 23).all()


# --- cost and threshold logic -----------------------------------------------

def test_error_cost_counts_missed_amounts_and_false_alarms():
    y = np.array([1, 1, 0, 0, 0])
    flagged = np.array([1, 0, 1, 1, 0])
    amounts = np.array([100.0, 40.0, 10.0, 10.0, 10.0])
    # one missed fraud worth $40, two false alarms at $5
    assert error_cost(y, flagged, amounts, false_alarm_cost=5) == 40 + 2 * 5


def test_pick_threshold_returns_the_minimum_cost_point():
    rng = np.random.default_rng(3)
    y = rng.uniform(size=2000) < 0.02
    scores = np.clip(y * 0.6 + rng.uniform(0, 0.5, 2000), 0, 1)
    amounts = rng.exponential(100, 2000)
    sweep = threshold_sweep(y, scores, amounts)
    t = pick_threshold(sweep)
    assert sweep.loc[sweep["threshold"] == t, "cost"].iloc[0] == sweep["cost"].min()


def test_flag_nothing_is_always_an_option():
    # A useless score should never be forced to raise alerts
    y = np.array([0] * 99 + [1])
    scores = np.linspace(1, 0, 100)  # fraud gets the lowest score
    amounts = np.ones(100)
    sweep = threshold_sweep(y, scores, amounts, false_alarm_cost=5)
    assert np.isinf(pick_threshold(sweep))


def test_summary_against_hand_computed_example():
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.2, 0.8, 0.1])
    amounts = np.array([50.0, 30.0, 5.0, 5.0])
    s = summarize(y, scores, amounts, threshold=0.5, false_alarm_cost=5)
    assert (s["caught"], s["missed"], s["false_alarms"]) == (1, 1, 1)
    assert s["precision"] == 0.5 and s["recall"] == 0.5
    assert s["error_cost"] == 30 + 5
    assert s["no_model_cost"] == 80
