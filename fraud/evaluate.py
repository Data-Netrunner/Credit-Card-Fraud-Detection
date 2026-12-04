"""
Scoring: ranking quality, business cost, and threshold selection.

Accuracy is useless here — 99.8% of transactions are legitimate, so a model
that never flags anything is 99.8% accurate. This module measures what a fraud
team actually cares about:

- AUPRC (average precision): how well the model ranks fraud above legitimate
  transactions, summarised over every threshold.
- Recall / precision at the chosen threshold: of the fraud, how much do we
  catch, and of the alerts, how many are real?
- Dollars: fraud dollars caught, and the total cost of the errors
  (missed fraud amounts + a fixed cost per false alarm).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud import config


def error_cost(y, flagged, amounts, false_alarm_cost=config.FALSE_ALARM_COST):
    """Missed fraud costs its amount; each false alarm costs a fixed fee."""
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(flagged).astype(bool)
    amounts = np.asarray(amounts, dtype=float)
    missed = amounts[y & ~flagged].sum()
    false_alarms = int((~y & flagged).sum())
    return float(missed + false_alarms * false_alarm_cost)


def threshold_sweep(y, scores, amounts, false_alarm_cost=config.FALSE_ALARM_COST):
    """Cost, precision and recall at every candidate threshold."""
    y = np.asarray(y).astype(bool)
    scores = np.asarray(scores, dtype=float)
    candidates = np.unique(np.quantile(scores, np.linspace(0.90, 1.0, 400)))
    candidates = np.unique(np.concatenate([candidates, np.linspace(0.01, 0.99, 99)]))
    # "Flag nothing" is always an option — a model has to beat it to be worth using
    candidates = np.append(candidates, np.inf)

    rows = []
    for t in candidates:
        flagged = scores >= t
        tp = int((y & flagged).sum())
        fp = int((~y & flagged).sum())
        rows.append({
            "threshold": float(t),
            "cost": error_cost(y, flagged, amounts, false_alarm_cost),
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "recall": tp / y.sum() if y.sum() else np.nan,
            "alerts": tp + fp,
        })
    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)


def pick_threshold(sweep: pd.DataFrame) -> float:
    """Lowest-cost threshold; ties go to the higher (fewer alerts) threshold."""
    best = sweep["cost"].min()
    return float(sweep.loc[sweep["cost"] == best, "threshold"].max())


def summarize(y, scores, amounts, threshold, false_alarm_cost=config.FALSE_ALARM_COST):
    """All headline metrics at a fixed threshold."""
    y = np.asarray(y).astype(bool)
    scores = np.asarray(scores, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    flagged = scores >= threshold

    tp = int((y & flagged).sum())
    fp = int((~y & flagged).sum())
    fn = int((y & ~flagged).sum())
    fraud_dollars = amounts[y].sum()
    no_model_cost = float(fraud_dollars)  # flag nothing -> every fraud dollar is lost
    cost = error_cost(y, flagged, amounts, false_alarm_cost)

    return {
        "auprc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "threshold": float(threshold),
        "fraud_cases": int(y.sum()),
        "caught": tp,
        "missed": fn,
        "false_alarms": fp,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "fraud_dollars_caught_pct": float(amounts[y & flagged].sum() / fraud_dollars) if fraud_dollars else float("nan"),
        "alerts_per_1000": 1000 * (tp + fp) / len(y),
        "error_cost": cost,
        "no_model_cost": no_model_cost,
        "cost_reduction_pct": 1 - cost / no_model_cost if no_model_cost else float("nan"),
    }


def bootstrap_ci(y, scores, threshold, n=config.N_BOOTSTRAP, seed=config.RANDOM_STATE):
    """
    95% intervals for AUPRC and recall by resampling the test set.

    The test set only holds a few dozen fraud cases, so a single number
    overstates how precisely we know performance. The interval says how much
    the result could move with a different sample of the same size.
    """
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    auprc, recall = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yb, sb = y[idx], scores[idx]
        if yb.sum() == 0:
            continue
        auprc.append(average_precision_score(yb, sb))
        recall.append(((sb >= threshold) & (yb == 1)).sum() / yb.sum())
    q = lambda a: tuple(np.percentile(a, [2.5, 97.5]))
    return {"auprc_ci": q(auprc), "recall_ci": q(recall)}
