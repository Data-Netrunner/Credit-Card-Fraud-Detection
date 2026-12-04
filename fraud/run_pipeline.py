"""
End-to-end run: load -> split -> train -> pick threshold -> test -> report.

    python -m fraud.run_pipeline

Writes every number the README quotes to reports/*.csv and every chart to
reports/charts/, then regenerates the README from those files.
"""

import json

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from fraud import charts, config, data, evaluate, leakage_check
from fraud.models import build_models
from fraud.split import time_split, xy


def main():
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = data.load()
    train, valid, test = time_split(df)
    X_tr, y_tr = xy(train)
    X_va, y_va = xy(valid)
    X_te, y_te = xy(test)

    split_info = pd.DataFrame([
        {"split": name, "rows": len(part), "fraud": int(part[config.TARGET].sum()),
         "fraud_rate": part[config.TARGET].mean(),
         "time_start_h": part[config.TIME_COL].min() / 3600, "time_end_h": part[config.TIME_COL].max() / 3600}
        for name, part in [("train", train), ("validation", valid), ("test", test)]
    ])
    split_info.to_csv(config.REPORTS_DIR / "splits.csv", index=False)

    results, test_scores, chosen_points, sweeps, fitted = [], {}, {}, {}, {}
    for name, model in build_models().items():
        model.fit(X_tr, y_tr)
        fitted[name] = model
        s_va = model.predict_proba(X_va)[:, 1]
        s_te = model.predict_proba(X_te)[:, 1]

        sweep = evaluate.threshold_sweep(y_va, s_va, X_va[config.AMOUNT_COL])
        threshold = evaluate.pick_threshold(sweep)
        sweeps[name] = (sweep, threshold)

        valid_summary = evaluate.summarize(y_va, s_va, X_va[config.AMOUNT_COL], threshold)
        test_summary = evaluate.summarize(y_te, s_te, X_te[config.AMOUNT_COL], threshold)
        ci = evaluate.bootstrap_ci(y_te, s_te, threshold)

        results.append({
            "model": name,
            "valid_auprc": valid_summary["auprc"],
            "valid_error_cost": valid_summary["error_cost"],
            **{f"test_{k}": v for k, v in test_summary.items()},
            "test_auprc_ci_low": ci["auprc_ci"][0], "test_auprc_ci_high": ci["auprc_ci"][1],
            "test_recall_ci_low": ci["recall_ci"][0], "test_recall_ci_high": ci["recall_ci"][1],
        })
        test_scores[name] = s_te
        if np.isfinite(threshold):
            chosen_points[name] = (test_summary["recall"], test_summary["precision"])

    comparison = pd.DataFrame(results)
    comparison.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)

    # The model is chosen on VALIDATION cost — the test set doesn't get a vote.
    best = comparison.loc[comparison["valid_error_cost"].idxmin(), "model"]
    best_sweep, best_threshold = sweeps[best]
    best_sweep.to_csv(config.REPORTS_DIR / "threshold_sweep_validation.csv", index=False)

    # How much the cost assumption matters: re-pick the threshold at other false-alarm costs
    s_va_best = fitted[best].predict_proba(X_va)[:, 1]
    s_te_best = test_scores[best]
    sens = []
    for fa_cost in [1, 2, 5, 10, 25, 50]:
        sw = evaluate.threshold_sweep(y_va, s_va_best, X_va[config.AMOUNT_COL], fa_cost)
        t = evaluate.pick_threshold(sw)
        m = evaluate.summarize(y_te, s_te_best, X_te[config.AMOUNT_COL], t, fa_cost)
        sens.append({"false_alarm_cost": fa_cost, "threshold": t, "recall": m["recall"],
                     "precision": m["precision"], "alerts_per_1000": m["alerts_per_1000"],
                     "cost_reduction_pct": m["cost_reduction_pct"]})
    pd.DataFrame(sens).to_csv(config.REPORTS_DIR / "cost_sensitivity.csv", index=False)

    perm = permutation_importance(
        fitted[best], X_va, y_va, scoring="average_precision",
        n_repeats=5, random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    importances = pd.Series(perm.importances_mean, index=X_va.columns).sort_values(ascending=False)
    importances.rename("auprc_drop").to_csv(config.REPORTS_DIR / "feature_importance.csv")

    leak = leakage_check.run(df)
    leak.to_csv(config.REPORTS_DIR / "leakage_check.csv", index=False)

    charts.leakage_comparison(leak)
    charts.pr_curves(y_te, test_scores, chosen_points)
    charts.cost_curve(best_sweep, best_threshold, len(X_va), best)
    charts.fraud_by_hour(df)
    charts.feature_importance(importances, best)

    meta = {
        "best_model": best,
        "rows_raw": 284807,
        "rows_after_dedup": len(df),
        "fraud_after_dedup": int(df[config.TARGET].sum()),
        "false_alarm_cost": config.FALSE_ALARM_COST,
        "median_amount_fraud": float(df.loc[df[config.TARGET] == 1, config.AMOUNT_COL].median()),
        "median_amount_legit": float(df.loc[df[config.TARGET] == 0, config.AMOUNT_COL].median()),
    }
    (config.REPORTS_DIR / "run_summary.json").write_text(json.dumps(meta, indent=2))

    print(comparison[["model", "valid_auprc", "test_auprc", "test_recall", "test_precision",
                      "test_cost_reduction_pct"]].round(3).to_string(index=False))
    print(f"\nChosen on validation: {best}")
    return comparison


if __name__ == "__main__":
    main()
    from tools.update_readme import main as update_readme
    update_readme()
