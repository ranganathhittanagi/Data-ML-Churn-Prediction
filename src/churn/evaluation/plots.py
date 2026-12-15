"""Charts shared by the exploration and model notebooks. Each function returns a matplotlib Figure,
so a notebook can both show it and log it to MLflow.

Colour rules for the whole project: churn is always orange, staying is always blue, and all
text uses neutral inks. Orange is light on white, so orange marks always carry a text label.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

CHURN_COLOR, STAYED_COLOR = "#f47230", "#257de0"
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"
_COUNT_CMAP = LinearSegmentedColormap.from_list(
    "counts", ["#f4f8fd", "#9cc2f0"]
)  # light enough for dark text


def style_axes(ax: Axes, grid_axis: str = "x") -> None:
    """Recessive axes: no box, light grid, neutral text."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_threshold_tradeoff(table: pd.DataFrame, threshold: float, beta: float) -> Figure:
    """Precision, recall and F-beta at every threshold, with the chosen threshold marked."""
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE, layout="constrained")
    series = [
        ("recall", "Recall: share of churners caught", CHURN_COLOR, 2),
        ("precision", "Precision: share of flagged who churn", STAYED_COLOR, 2),
        ("f_beta", f"F{beta:g}: the score we maximize", INK, 2.6),
    ]
    for column, label, color, width in series:
        ax.plot(table["threshold"], table[column], color=color, linewidth=width, label=label)
    chosen = table.loc[(table["threshold"] - threshold).abs().idxmin()]
    ax.axvline(threshold, color=INK_2, linewidth=1, linestyle="--")
    ax.annotate(
        f"chosen threshold {threshold:.2f}\n"
        f"recall {chosen['recall']:.0%}, precision {chosen['precision']:.0%}",
        (threshold, 0.06),
        xytext=(8, 0),
        textcoords="offset points",
        color=INK,
        fontsize=9,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Decision threshold: flag a customer when P(churn) ≥ threshold", color=INK_2)
    style_axes(ax, grid_axis="y")
    # Below the chart: precision gets noisy at high thresholds, where very few customers are flagged.
    fig.legend(loc="outside lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title("Choosing the threshold on the validation set", loc="left", color=INK, fontsize=12)
    return fig


def plot_curves(
    table: pd.DataFrame, threshold: float, roc_auc: float, pr_auc: float, base_rate: float
) -> Figure:
    """ROC curve and precision-recall curve, each against its 'random guess' baseline."""
    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE)
    curve = table.dropna(subset=["precision"])
    chosen = table.loc[(table["threshold"] - threshold).abs().idxmin()]

    roc_ax.plot(np.r_[1.0, table["fpr"], 0.0], np.r_[1.0, table["recall"], 0.0], color=INK, linewidth=2)
    roc_ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1, linestyle="--")
    roc_ax.text(0.62, 0.52, "random guess", color=INK_2, fontsize=9, rotation=0)
    roc_ax.set_xlabel("False positive rate: share of stayers flagged", color=INK_2)
    roc_ax.set_ylabel("Recall: share of churners caught", color=INK_2)
    roc_ax.set_title(f"ROC curve · AUC {roc_auc:.3f}", loc="left", color=INK, fontsize=11)

    pr_ax.plot(curve["recall"], curve["precision"], color=INK, linewidth=2)
    pr_ax.axhline(base_rate, color=INK_2, linewidth=1, linestyle="--")
    pr_ax.text(0.02, base_rate + 0.02, f"random guess = churn rate {base_rate:.1%}", color=INK_2, fontsize=9)
    pr_ax.set_xlabel("Recall: share of churners caught", color=INK_2)
    pr_ax.set_ylabel("Precision: share of flagged who churn", color=INK_2)
    pr_ax.set_title(f"Precision-recall curve · AUC {pr_auc:.3f}", loc="left", color=INK, fontsize=11)

    # Label offsets keep the text off each curve: right of the ROC point, below-left of the PR point.
    for ax, x, y, offset, align in [
        (roc_ax, chosen["fpr"], chosen["recall"], (10, -14), "left"),
        (pr_ax, chosen["recall"], chosen["precision"], (-10, -16), "right"),
    ]:
        ax.plot(x, y, "o", markersize=8, color=INK, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(
            f"threshold {threshold:.2f}",
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha=align,
            color=INK,
            fontsize=9,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        style_axes(ax, grid_axis="both")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(m: dict[str, float], title: str) -> Figure:
    """2x2 grid of outcomes at one threshold, in business words."""
    cells = [
        [("tn", "Stayed, left alone"), ("fp", "Stayed, but flagged\n(wasted offer)")],
        [("fn", "Churned, missed"), ("tp", "Churned, caught")],
    ]
    values = np.array([[m[key] for key, _ in row] for row in cells], dtype=float)
    total = values.sum()
    fig, ax = plt.subplots(figsize=(6.2, 4.6), facecolor=SURFACE)
    ax.imshow(values, cmap=_COUNT_CMAP, vmin=0, vmax=values.max())
    for i, row in enumerate(cells):
        for j, (_key, words) in enumerate(row):
            ax.text(j, i - 0.12, f"{int(values[i, j]):,}", ha="center", va="center", fontsize=16, color=INK)
            ax.text(
                j,
                i + 0.2,
                f"{words}\n{values[i, j] / total:.0%} of customers",
                ha="center",
                va="center",
                fontsize=9,
                color=INK,
            )
    ax.set_xticks([0, 1], ["Predicted: stays", "Predicted: churns"])
    ax.set_yticks([0, 1], ["Actually stayed", "Actually churned"])
    ax.tick_params(which="both", colors=INK, length=0, labelsize=10)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=3)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    return fig


def plot_feature_weights(
    names: Sequence[str], values: Sequence[float], title: str, top_n: int = 20, signed: bool = True
) -> Figure:
    """Horizontal bars for the top_n largest weights.

    signed=True (coefficients): orange bars raise churn, blue bars lower it.
    signed=False (importances): one neutral colour, since importance has no direction.
    """
    data = pd.DataFrame({"name": names, "value": values})
    data = data.reindex(data["value"].abs().sort_values(ascending=False).index).head(top_n).iloc[::-1]
    colors = [CHURN_COLOR if v > 0 else STAYED_COLOR for v in data["value"]] if signed else INK_2
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(data) + 1.4), facecolor=SURFACE)
    ax.barh(data["name"], data["value"], height=0.6, color=colors)
    span = data["value"].abs().max()
    for y, v in enumerate(data["value"]):
        ax.text(
            v + (0.015 * span if v >= 0 else -0.015 * span),
            y,
            f"{v:+.2f}" if signed else f"{v:.3f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=8.5,
            color=INK,
        )
    if signed:
        ax.axvline(0, color=INK_2, linewidth=1)
        ax.set_xlim(-span * 1.25, span * 1.25)
        ax.legend(
            handles=[
                Patch(color=CHURN_COLOR, label="raises churn"),
                Patch(color=STAYED_COLOR, label="lowers churn"),
            ],
            loc="lower right",
            frameon=False,
            fontsize=9,
            labelcolor=INK,
        )
    else:
        ax.set_xlim(0, span * 1.15)
    style_axes(ax, grid_axis="x")
    ax.tick_params(axis="y", labelsize=8.5, colors=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    return fig
