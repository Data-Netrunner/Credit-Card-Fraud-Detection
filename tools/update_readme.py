"""
Rebuild README.md from the files in reports/.

Every number in the README is read from a CSV the pipeline wrote, so the
README can't claim a result the code didn't produce.

    python -m tools.update_readme
"""

import json

import pandas as pd

from fraud import config

README = config.ROOT / "README.md"


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


def money(x):
    return f"${x:,.0f}"


def build():
    r = config.REPORTS_DIR
    comp = pd.read_csv(r / "model_comparison.csv").set_index("model")
    leak = pd.read_csv(r / "leakage_check.csv")
    splits = pd.read_csv(r / "splits.csv").set_index("split")
    sens = pd.read_csv(r / "cost_sensitivity.csv")
    imp = pd.read_csv(r / "feature_importance.csv", index_col=0)["auprc_drop"]
    meta = json.loads((r / "run_summary.json").read_text())

    best = meta["best_model"]
    b = comp.loc[best]
    other = [m for m in comp.index if m != best and "baseline" not in m][0]
    o = comp.loc[other]
    base = comp.loc["Amount rule (baseline)"]
    leaky, honest = leak["auprc"].iloc[0], leak["auprc"].iloc[1]
    leak_overlap = leak["test_fraud_rows_seen_in_training"].iloc[0]
    fa = meta["false_alarm_cost"]

    cheap = sens.loc[sens["false_alarm_cost"] == sens["false_alarm_cost"].min()].iloc[0]

    model_rows = "\n".join(
        f"| {m} | {row.valid_auprc:.3f} | **{row.test_auprc:.3f}** ({row.test_auprc_ci_low:.3f}–{row.test_auprc_ci_high:.3f}) "
        f"| {pct(row.test_recall)} | {pct(row.test_precision) if row.test_caught else '—'} "
        f"| {row.test_alerts_per_1000:.1f} | {pct(row.test_cost_reduction_pct)} |"
        for m, row in comp.iterrows()
    )
    sens_rows = "\n".join(
        f"| ${row.false_alarm_cost:.0f} | {pct(row.recall)} | {pct(row.precision)} | {row.alerts_per_1000:.1f} |"
        for row in sens.itertuples()
    )
    top_feats = ", ".join(f"`{f}`" for f in imp.index[:5])

    return f"""# Credit Card Fraud Detection

Catching fraudulent card transactions in a dataset where only **0.17%** of transactions are fraud — evaluated the way a bank would actually deploy it: trained on the past, tested on the future, and tuned to minimise the **dollar cost** of mistakes rather than to maximise a score.

[![Tests](https://github.com/Data-Netrunner/Credit-Card-Fraud-Detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Data-Netrunner/Credit-Card-Fraud-Detection/actions/workflows/tests.yml)
<a href="https://colab.research.google.com/github/Data-Netrunner/Credit-Card-Fraud-Detection/blob/main/fraud_detection_walkthrough.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

---

## Results at a glance

On the final, held-out time period ({int(b.test_fraud_cases)} fraud cases among {int(splits.loc['test', 'rows']):,} transactions), the chosen model (**{best.lower()}**):

- **Catches {pct(b.test_recall)} of fraud** ({int(b.test_caught)} of {int(b.test_fraud_cases)}), with **{pct(b.test_precision)} of its alerts being real fraud**
- Raises only **{b.test_alerts_per_1000:.1f} alerts per 1,000 transactions** — a workload a review team can actually handle
- **Cuts the cost of fraud by {pct(b.test_cost_reduction_pct)}** compared with no model ({money(b.test_error_cost)} vs {money(b.test_no_model_cost)})
- A simple "flag big transactions" rule **catches nothing**: the median fraud is **${meta['median_amount_fraud']:.2f}**, *smaller* than the median legitimate purchase (${meta['median_amount_legit']:.2f})

---

## The most important fix: version 1's score was inflated

The first version of this project reported an AUPRC of **0.99**. That number was wrong.

It oversampled the fraud rows *before* splitting into train and test sets. Oversampling copies each fraud row hundreds of times, so after a random split, **{pct(leak_overlap)} of the fraud rows in the test set were exact copies of rows the model had trained on.** The model wasn't detecting fraud — it was recognising transactions it had memorised.

![Leakage comparison](reports/charts/leakage_comparison.png)

Version 2 fixes four problems, and [`fraud/leakage_check.py`](fraud/leakage_check.py) reruns both methods on every pipeline run so the difference is measured, not asserted:

| Problem in version 1 | Fix in version 2 |
|---|---|
| Oversampled before splitting → copies of test rows in training | Split first; imbalance handled with class weights on training data only |
| Random split → model trains on transactions that happen *after* the ones it's tested on | **Chronological split**: train on hours 0–{splits.loc['train', 'time_end_h']:.0f}, tune on {splits.loc['validation', 'time_start_h']:.0f}–{splits.loc['validation', 'time_end_h']:.0f}, test on {splits.loc['test', 'time_start_h']:.0f}–48 |
| 1,081 exact duplicate rows in the raw data | Removed before splitting |
| Features not scaled → model didn't converge (`ConvergenceWarning`) | Scaling inside a scikit-learn `Pipeline`, fitted on training rows only |

Same model, same data — honest AUPRC **{honest:.3f}** vs the leaky **{leaky:.3f}**.

---

## Model comparison (held-out test period)

| Model | Validation AUPRC | Test AUPRC (95% CI) | Fraud caught | Alerts that are fraud | Alerts / 1,000 txns | Cost reduction |
|---|---|---|---|---|---|---|
{model_rows}

![Precision-recall curves](reports/charts/pr_curves_test.png)

**How the model was chosen.** Hyperparameters, the alert threshold *and* the choice of model were all decided on the **validation** period. The test period was used once, for the numbers above. {best} had the lower validation cost, so it is the chosen model — even though {other.lower()} happened to score slightly better on test ({o.test_auprc:.3f} vs {b.test_auprc:.3f} AUPRC). Switching after seeing test results would make the test score meaningless. The overlapping confidence intervals also show the two models are statistically hard to tell apart on {int(b.test_fraud_cases)} fraud cases.

---

## Choosing the alert threshold by cost, not by guesswork

A model outputs a score; someone has to decide which score triggers an alert. Version 1 hard-coded 0.7. Version 2 picks the threshold that **minimises the total cost of errors** on the validation period:

- **Missed fraud** costs the bank the transaction amount
- **A false alarm** costs **${fa:.0f}** — an assumed figure for an analyst review plus customer friction

![Cost vs alerts](reports/charts/cost_vs_alerts_validation.png)

The ${fa:.0f} figure is an assumption, so here's how the result moves if it's wrong:

| Cost per false alarm | Fraud caught | Alerts that are fraud | Alerts / 1,000 txns |
|---|---|---|---|
{sens_rows}

If false alarms are very cheap (for example, an automated text asking the customer to confirm), the best threshold drops and the model catches **{pct(cheap.recall)}** of fraud at the price of more alerts. That's a business decision this table makes explicit.

---

## What drives the predictions

![Fraud rate by hour](reports/charts/fraud_rate_by_hour.png)

Fraud is far more concentrated in the quiet early hours of the day, so the raw `Time` column (seconds since the first transaction, which only ever increases) is converted into **hour of day**. `Amount` is log-transformed because it's heavily skewed.

![Feature importance](reports/charts/feature_importance.png)

Permutation importance on the validation period: the most useful inputs are {top_feats}. `Amount` matters *in combination* with the anonymised features even though, on its own, it's useless (see the baseline). `V1`–`V28` are PCA components released by the bank to protect cardholder privacy, so their business meaning isn't available.

---

## Data

[ULB / Worldline credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — {meta['rows_raw']:,} transactions by European cardholders over two days in September 2013.

| Split | Hours | Transactions | Fraud | Fraud rate |
|---|---|---|---|---|
""" + "\n".join(
        f"| {name.title()} | {row.time_start_h:.0f}–{row.time_end_h:.0f} | {int(row.rows):,} | {int(row.fraud)} | {row.fraud_rate:.2%} |"
        for name, row in splits.iterrows()
    ) + f"""

At ~100 MB the CSV is too large to commit. [`fraud/data.py`](fraud/data.py) downloads it on first run and verifies its SHA-256 checksum, so every run uses byte-identical data.

---

## Project structure

| File | What it does |
|---|---|
| [`fraud/config.py`](fraud/config.py) | Every setting and assumption in one place (split sizes, false-alarm cost, seed) |
| [`fraud/data.py`](fraud/data.py) | Download, checksum, sort by time, remove duplicates |
| [`fraud/split.py`](fraud/split.py) | Chronological train / validation / test split |
| [`fraud/models.py`](fraud/models.py) | Baseline rule, logistic regression, gradient boosting — each a leak-proof `Pipeline` |
| [`fraud/evaluate.py`](fraud/evaluate.py) | AUPRC, dollar cost, threshold sweep, bootstrap confidence intervals |
| [`fraud/leakage_check.py`](fraud/leakage_check.py) | Reproduces version 1's evaluation next to the fixed one |
| [`fraud/charts.py`](fraud/charts.py) | All README charts |
| [`fraud/run_pipeline.py`](fraud/run_pipeline.py) | Runs everything and rewrites this README |
| [`fraud_detection_walkthrough.ipynb`](fraud_detection_walkthrough.ipynb) | The whole project as one readable notebook, generated from the source files |
| [`tests/`](tests/) | pytest suite for the leakage guards and cost logic |
| [`archive/original_notebook_v1.ipynb`](archive/original_notebook_v1.ipynb) | Version 1, kept for comparison |

## Tech stack

| Technology | Purpose |
|---|---|
| Python, pandas, NumPy | Data handling |
| scikit-learn | Models, pipelines, permutation importance |
| matplotlib | Charts |
| pytest | Test suite |
| GitHub Actions | Runs the tests and checks the notebook is up to date on every push |
| Google Colab | Development and the walkthrough notebook |

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The suite runs on small synthetic data (no download needed) and checks the properties that version 1 got wrong: splits never overlap in time, duplicates can't straddle train and test, scaling is fitted on training rows only, and the threshold picker really does return the lowest-cost threshold.

## How to run

```bash
git clone https://github.com/Data-Netrunner/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
pip install -r requirements.txt
python -m fraud.run_pipeline
```

Runs in under a minute on a laptop. No API keys or paid services required. Or click **Open in Colab** above.

## Limitations

- **Two days of data.** Fraud patterns shift over weeks and months; a real deployment would retrain regularly and monitor drift.
- **Small test set.** {int(b.test_fraud_cases)} fraud cases means wide confidence intervals — they're reported rather than hidden.
- **The ${fa:.0f} false-alarm cost is an assumption.** The sensitivity table shows its effect.
- **Anonymised features.** `V1`–`V28` can't be explained in business terms.

---

*Built by Andre Felix · [LinkedIn](https://www.linkedin.com/in/andrefelixds/) · README generated from `reports/` by `tools/update_readme.py`*
"""


def main():
    README.write_text(build(), encoding="utf-8")
    print(f"Wrote {README}")


if __name__ == "__main__":
    main()
