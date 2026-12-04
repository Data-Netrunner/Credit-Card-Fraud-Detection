"""
The models being compared.

Every model is a scikit-learn Pipeline, so any preprocessing (scaling, feature
engineering) is fitted on the training rows only and simply *applied* to
validation and test rows. Fitting a scaler on the full dataset is a quieter
form of leakage — the Pipeline makes it impossible.

Models:
- Amount rule:          a simple business rule ("flag big transactions"), the
                        bar any model has to clear to be worth deploying
- Logistic regression:  interpretable linear model (the version-1 model, now
                        with scaling and enough iterations to converge)
- Gradient boosting:    scikit-learn's HistGradientBoostingClassifier, which
                        captures non-linear patterns the linear model can't

Hyperparameters were chosen by validation-set AUPRC only. The test set is
never used to choose anything.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud import config


class TimeFeatures(BaseEstimator, TransformerMixin):
    """
    Replace raw `Time` (seconds since the first transaction) with hour of day.

    Raw `Time` only ever increases, so in a chronological split every test
    value is larger than anything seen in training — the model would be
    extrapolating. Hour of day repeats, so it carries real signal (fraud is
    relatively more common overnight) without that problem.
    `Amount` is log-transformed because it's heavily right-skewed.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["hour"] = (X[config.TIME_COL] // 3600) % 24
        X["log_amount"] = np.log1p(X[config.AMOUNT_COL])
        return X.drop(columns=[config.TIME_COL])


class AmountRule(BaseEstimator, ClassifierMixin):
    """Baseline: the bigger the transaction, the more suspicious."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        amt = np.asarray(X[config.AMOUNT_COL], dtype=float)
        score = amt / (amt.max() + 1e-9) if amt.max() > 0 else np.zeros_like(amt)
        return np.column_stack([1 - score, score])


def build_models():
    return {
        "Amount rule (baseline)": AmountRule(),
        "Logistic regression": Pipeline([
            ("features", TimeFeatures()),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced", max_iter=2000, random_state=config.RANDOM_STATE
            )),
        ]),
        "Gradient boosting": Pipeline([
            ("features", TimeFeatures()),
            ("model", HistGradientBoostingClassifier(
                learning_rate=0.03,
                max_iter=800,
                max_leaf_nodes=31,
                min_samples_leaf=40,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=50,
                random_state=config.RANDOM_STATE,
            )),
        ]),
    }
