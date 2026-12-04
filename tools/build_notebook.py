"""
Generate fraud_detection_walkthrough.ipynb from the repo's source files.

The notebook is a DERIVED ARTIFACT: every code cell is read straight from the
fraud/*.py modules at build time, so it can't drift from the real code. CI runs
`--check` and fails if someone edits a module without rebuilding.

The final cells run the pipeline and display the charts, so the notebook works
top-to-bottom in Google Colab.

    python tools/build_notebook.py
    python tools/build_notebook.py --check
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "fraud_detection_walkthrough.ipynb"
REPO = "https://github.com/Data-Netrunner/Credit-Card-Fraud-Detection"

SECTIONS = [
    ("fraud/config.py", "1. Configuration and assumptions",
     "Every setting lives here — including the **$5 false-alarm cost** that drives "
     "threshold selection. It's an assumption, and the README shows how results move if it changes."),
    ("fraud/data.py", "2. Load and clean",
     "Downloads the dataset once, verifies its checksum, sorts by time and removes "
     "the 1,081 exact duplicate rows — duplicates that straddle train and test are a form of leakage."),
    ("fraud/split.py", "3. Chronological split",
     "Train on the earliest 60% of transactions, choose the threshold on the next 20%, "
     "report on the final 20%. A fraud model in production is always scoring the future."),
    ("fraud/models.py", "4. Models",
     "A business-rule baseline, logistic regression and gradient boosting. Each is a "
     "scikit-learn `Pipeline`, so scaling and feature engineering are fitted on training rows only."),
    ("fraud/evaluate.py", "5. Evaluation in dollars",
     "AUPRC measures ranking quality; the cost function measures what the bank cares "
     "about: missed fraud dollars plus the cost of reviewing false alarms."),
    ("fraud/leakage_check.py", "6. Measuring version 1's leak",
     "Runs version 1's method (oversample, then random split) next to the fixed method, "
     "on the same model and data."),
    ("fraud/charts.py", "7. Charts", "Static charts used in the README."),
    ("fraud/run_pipeline.py", "8. Pipeline", "Ties everything together and writes `reports/`."),
]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


def build():
    cells = [
        md(f'<a href="https://colab.research.google.com/github/Data-Netrunner/Credit-Card-Fraud-Detection/'
           f'blob/main/fraud_detection_walkthrough.ipynb" target="_parent"><img '
           f'src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>'),
        md("# Credit Card Fraud Detection — walkthrough\n\n"
           "This notebook shows every module of the project in order, then runs the full pipeline.\n\n"
           f"It is generated from the source files in [the repo]({REPO}) by `tools/build_notebook.py`, "
           "so it always matches the real code. Results and charts are in the README.\n\n"
           "**To run it in Colab:** *Runtime → Run all*. Only the setup and pipeline cells execute; the module listings are for reading."),
        md("## Setup (Colab)"),
        code("import os, sys\n"
             "if not os.path.exists('fraud'):\n"
             f"    !git clone -q {REPO}.git\n"
             "    %cd Credit-Card-Fraud-Detection\n"
             "!pip install -q -r requirements.txt\n"
             "sys.path.insert(0, os.getcwd())"),
    ]
    for path, title, prose in SECTIONS:
        src = (ROOT / path).read_text(encoding="utf-8").rstrip() + "\n"
        cells.append(md(f"## {title}\n\n{prose}\n\n*Source: [`{path}`]({REPO}/blob/main/{path})*"))
        # Shown as a code block rather than a runnable cell, so "Run all" in Colab
        # executes only the setup and pipeline cells (the modules are imported there).
        cells.append(md(f"```python\n{src}```"))
    cells += [
        md("## Run the pipeline\n\nDownloads the data on first run (~100 MB), trains all models, "
           "and writes every result to `reports/`. Takes about a minute."),
        code("from fraud.run_pipeline import main\ncomparison = main()"),
        md("## Results"),
        code("from IPython.display import Image, display\n"
             "for chart in ['leakage_comparison', 'pr_curves_test', 'cost_vs_alerts_validation',\n"
             "              'fraud_rate_by_hour', 'feature_importance']:\n"
             "    display(Image(f'reports/charts/{chart}.png'))"),
    ]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "colab": {"provenance": []}},
        "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if the notebook is out of date")
    args = ap.parse_args()
    content = build()
    if args.check:
        current = NOTEBOOK.read_text(encoding="utf-8") if NOTEBOOK.exists() else ""
        if current != content:
            print("Notebook is stale. Run: python tools/build_notebook.py")
            sys.exit(1)
        print("Notebook is up to date.")
    else:
        NOTEBOOK.write_text(content, encoding="utf-8")
        print(f"Wrote {NOTEBOOK}")


if __name__ == "__main__":
    main()
