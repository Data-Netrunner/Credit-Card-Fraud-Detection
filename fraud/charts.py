"""
Static charts for the README. Colors follow a fixed categorical order so each
model keeps the same color in every chart; the baseline is always gray.
"""

import matplotlib

matplotlib.use("Agg")  # headless: works in CI and Colab alike
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from fraud import config

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
GRAY = "#9c9c9c"
COLORS = {
    "Logistic regression": "#257de0",
    "Gradient boosting": "#f47230",
    "Amount rule (baseline)": GRAY,
}

plt.rcParams.update({
    "figure.dpi": 130,
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "legend.labelcolor": INK,
})


def _save(fig, name):
    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.CHARTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def leakage_comparison(leak_df):
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    labels = ["Version 1\n(oversample, then random split)", "Version 2\n(time split, past → future)"]
    vals = leak_df["auprc"].to_numpy()
    ax.barh(labels, vals, color=[GRAY, COLORS["Gradient boosting"]], height=0.5)
    for y, v in enumerate(vals):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", color=INK, fontweight="bold")
    ax.set_xlim(0, 1.12)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test AUPRC (same logistic regression both times)")
    ax.set_title("Fixing the leak: the version 1 score was inflated")
    return _save(fig, "leakage_comparison.png")


def pr_curves(y_test, scores_by_model, chosen_points):
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, scores in scores_by_model.items():
        if "baseline" in name:
            continue  # sits on the floor (AUPRC ~0.001); reported in the table instead
        p, r, _ = precision_recall_curve(y_test, scores)
        style = {"linestyle": "--", "linewidth": 1.5} if "baseline" in name else {"linewidth": 2}
        ax.plot(r, p, color=COLORS[name], label=name, **style)
        if name in chosen_points:
            rec, prec = chosen_points[name]
            ax.scatter([rec], [prec], s=70, color=COLORS[name], edgecolor="white", linewidth=2, zorder=5)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of alerts that are fraud)")
    ax.set_title("Precision-recall on the held-out test period")
    ax.legend(loc="lower left")
    ax.text(0.0, -0.2, "Dots mark the alert threshold each model chose on the validation period.\n"
            f"Random guessing scores {np.mean(y_test):.2%} precision.",
            transform=ax.transAxes, color=INK_2, fontsize=9)
    return _save(fig, "pr_curves_test.png")


def cost_curve(sweep, chosen_threshold, n_rows, model_name):
    s = sweep[np.isfinite(sweep["threshold"])].copy()
    s["alerts_per_1000"] = 1000 * s["alerts"] / n_rows
    s = s.sort_values("alerts_per_1000")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(s["alerts_per_1000"], s["cost"], color=COLORS[model_name], linewidth=2)
    best = sweep.loc[sweep["threshold"] == chosen_threshold].iloc[0]
    bx = 1000 * best["alerts"] / n_rows
    ax.scatter([bx], [best["cost"]], s=70, color=COLORS[model_name], edgecolor="white", linewidth=2, zorder=5)
    ax.annotate(f"lowest cost: ${best['cost']:,.0f}\n{bx:.1f} alerts per 1,000 transactions",
                (bx, best["cost"]), xytext=(25, 40), textcoords="offset points", color=INK, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": INK_2})
    ax.set_xlim(0, 10)
    ax.set_ylim(0, s.loc[s["alerts_per_1000"] <= 10, "cost"].max() * 1.15)
    ax.set_xlabel("Alerts per 1,000 transactions (lower threshold → more alerts)")
    ax.set_ylabel("Cost of errors ($)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.0f}"))
    ax.set_title(f"Choosing the alert threshold ({model_name}, validation period)")
    ax.text(0.0, -0.24, f"Cost = missed fraud dollars + ${config.FALSE_ALARM_COST:.0f} per false alarm (assumed review cost).",
            transform=ax.transAxes, color=INK_2, fontsize=9)
    return _save(fig, "cost_vs_alerts_validation.png")


def fraud_by_hour(df):
    hour = (df[config.TIME_COL] // 3600) % 24
    rate = df.groupby(hour)[config.TARGET].mean() * 100
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(rate.index, rate.values, color=COLORS["Logistic regression"], width=0.8)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day (hours since the first transaction, mod 24 — the data's clock has no time zone)")
    ax.set_ylabel("Fraud rate (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Fraud rate spikes in the quiet early hours")
    return _save(fig, "fraud_rate_by_hour.png")


def feature_importance(importances, model_name, top=10):
    imp = importances.sort_values(ascending=True).tail(top)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color=COLORS[model_name], height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Drop in validation AUPRC when the feature is shuffled")
    ax.set_title(f"What the {model_name.lower()} model relies on")
    return _save(fig, "feature_importance.png")
