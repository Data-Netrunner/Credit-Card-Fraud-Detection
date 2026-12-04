# Credit Card Fraud Detection

Catching fraudulent card transactions in a dataset where only **0.17%** of transactions are fraud — evaluated the way a bank would actually deploy it: trained on the past, tested on the future, and tuned to minimise the **dollar cost** of mistakes rather than to maximise a score.

[![Tests](https://github.com/Data-Netrunner/Credit-Card-Fraud-Detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Data-Netrunner/Credit-Card-Fraud-Detection/actions/workflows/tests.yml)
<a href="https://colab.research.google.com/github/Data-Netrunner/Credit-Card-Fraud-Detection/blob/main/fraud_detection_walkthrough.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

---

## Results at a glance

On the final, held-out time period (74 fraud cases among 56,746 transactions), the chosen model (**logistic regression**):

- **Catches 66% of fraud** (49 of 74), with **92% of its alerts being real fraud**
- Raises only **0.9 alerts per 1,000 transactions** — a workload a review team can actually handle
- **Cuts the cost of fraud by 57%** compared with no model ($3,357 vs $7,728)
- A simple "flag big transactions" rule **catches nothing**: the median fraud is **$9.82**, *smaller* than the median legitimate purchase ($22.00)

---

## The most important fix: version 1's score was inflated

The first version of this project reported an AUPRC of **0.99**. That number was wrong.

It oversampled the fraud rows *before* splitting into train and test sets. Oversampling copies each fraud row hundreds of times, so after a random split, **100% of the fraud rows in the test set were exact copies of rows the model had trained on.** The model wasn't detecting fraud — it was recognising transactions it had memorised.

![Leakage comparison](reports/charts/leakage_comparison.png)

Version 2 fixes four problems, and [`fraud/leakage_check.py`](fraud/leakage_check.py) reruns both methods on every pipeline run so the difference is measured, not asserted:

| Problem in version 1 | Fix in version 2 |
|---|---|
| Oversampled before splitting → copies of test rows in training | Split first; imbalance handled with class weights on training data only |
| Random split → model trains on transactions that happen *after* the ones it's tested on | **Chronological split**: train on hours 0–33, tune on 33–40, test on 40–48 |
| 1,081 exact duplicate rows in the raw data | Removed before splitting |
| Features not scaled → model didn't converge (`ConvergenceWarning`) | Scaling inside a scikit-learn `Pipeline`, fitted on training rows only |

Same model, same data — honest AUPRC **0.755** vs the leaky **0.989**.

---

## Model comparison (held-out test period)

| Model | Validation AUPRC | Test AUPRC (95% CI) | Fraud caught | Alerts that are fraud | Alerts / 1,000 txns | Cost reduction |
|---|---|---|---|---|---|---|
| Amount rule (baseline) | 0.002 | **0.001** (0.001–0.003) | 0% | — | 0.3 | -1% |
| Logistic regression | 0.778 | **0.755** (0.645–0.854) | 66% | 92% | 0.9 | 57% |
| Gradient boosting | 0.763 | **0.783** (0.700–0.864) | 76% | 71% | 1.4 | 64% |

![Precision-recall curves](reports/charts/pr_curves_test.png)

**How the model was chosen.** Hyperparameters, the alert threshold *and* the choice of model were all decided on the **validation** period. The test period was used once, for the numbers above. Logistic regression had the lower validation cost, so it is the chosen model — even though gradient boosting happened to score slightly better on test (0.783 vs 0.755 AUPRC). Switching after seeing test results would make the test score meaningless. The overlapping confidence intervals also show the two models are statistically hard to tell apart on 74 fraud cases.

---

## Choosing the alert threshold by cost, not by guesswork

A model outputs a score; someone has to decide which score triggers an alert. Version 1 hard-coded 0.7. Version 2 picks the threshold that **minimises the total cost of errors** on the validation period:

- **Missed fraud** costs the bank the transaction amount
- **A false alarm** costs **$5** — an assumed figure for an analyst review plus customer friction

![Cost vs alerts](reports/charts/cost_vs_alerts_validation.png)

The $5 figure is an assumption, so here's how the result moves if it's wrong:

| Cost per false alarm | Fraud caught | Alerts that are fraud | Alerts / 1,000 txns |
|---|---|---|---|
| $1 | 85% | 18% | 6.0 |
| $2 | 85% | 18% | 6.0 |
| $5 | 66% | 92% | 0.9 |
| $10 | 66% | 92% | 0.9 |
| $25 | 66% | 92% | 0.9 |
| $50 | 66% | 92% | 0.9 |

If false alarms are very cheap (for example, an automated text asking the customer to confirm), the best threshold drops and the model catches **85%** of fraud at the price of more alerts. That's a business decision this table makes explicit.

---

## What drives the predictions

![Fraud rate by hour](reports/charts/fraud_rate_by_hour.png)

Fraud is far more concentrated in the quiet early hours of the day, so the raw `Time` column (seconds since the first transaction, which only ever increases) is converted into **hour of day**. `Amount` is log-transformed because it's heavily skewed.

![Feature importance](reports/charts/feature_importance.png)

Permutation importance on the validation period: the most useful inputs are `Amount`, `V2`, `V20`, `V7`, `V5`. `Amount` matters *in combination* with the anonymised features even though, on its own, it's useless (see the baseline). `V1`–`V28` are PCA components released by the bank to protect cardholder privacy, so their business meaning isn't available.

---

## Data

[ULB / Worldline credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions by European cardholders over two days in September 2013.

| Split | Hours | Transactions | Fraud | Fraud rate |
|---|---|---|---|---|
| Train | 0–33 | 170,235 | 342 | 0.20% |
| Validation | 33–40 | 56,745 | 57 | 0.10% |
| Test | 40–48 | 56,746 | 74 | 0.13% |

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
- **Small test set.** 74 fraud cases means wide confidence intervals — they're reported rather than hidden.
- **The $5 false-alarm cost is an assumption.** The sensitivity table shows its effect.
- **Anonymised features.** `V1`–`V28` can't be explained in business terms.

---

*Built by Andre Felix · [LinkedIn](https://www.linkedin.com/in/andrefelixds/) · README generated from `reports/` by `tools/update_readme.py`*
