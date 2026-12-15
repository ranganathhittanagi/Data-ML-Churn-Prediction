"""The evaluation every model gets, in one call (shared by notebooks 05 and 06; notebook 04 shows each step).

1. Pick the decision threshold with the best F-beta on the validation rows.
2. Score validation (at 0.5 and at that threshold) and test (at that threshold, once).
3. Draw the threshold trade-off, the ROC and precision-recall curves, and both confusion matrices.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from matplotlib.figure import Figure
from pyspark.sql import DataFrame

from churn.evaluation.metrics import best_threshold, evaluate, threshold_table
from churn.evaluation.plots import plot_confusion_matrix, plot_curves, plot_threshold_tradeoff


@dataclass
class EvaluationResult:
    threshold: float
    validation: dict[str, float]
    validation_at_default: dict[str, float]
    test: dict[str, float]
    threshold_table: pd.DataFrame
    figures: dict[str, Figure] = field(default_factory=dict)


def evaluate_model(
    val_scored: DataFrame,
    test_scored: DataFrame,
    label_col: str,
    prob_col: str,
    beta: float,
    raw_prediction_col: str = "rawPrediction",
) -> EvaluationResult:
    """Threshold on validation, metrics on validation and test, and the standard charts.

    raw_prediction_col is the score the AUC metrics rank by: Spark models provide "rawPrediction";
    for any other model, pass the probability column itself.
    """
    table = threshold_table(val_scored, label_col, prob_col, beta=beta)
    threshold = best_threshold(table)
    validation = evaluate(val_scored, label_col, prob_col, threshold, beta, raw_prediction_col)
    validation_at_default = evaluate(val_scored, label_col, prob_col, 0.5, beta, raw_prediction_col)
    test = evaluate(test_scored, label_col, prob_col, threshold, beta, raw_prediction_col)
    base_rate = (validation["tp"] + validation["fn"]) / sum(validation[k] for k in ("tp", "fp", "fn", "tn"))
    figures = {
        "threshold_tradeoff": plot_threshold_tradeoff(table, threshold, beta),
        "roc_pr_curves_validation": plot_curves(
            table, threshold, validation["roc_auc"], validation["pr_auc"], base_rate
        ),
        "confusion_matrix_validation": plot_confusion_matrix(
            validation, f"Validation set · threshold {threshold:.2f}"
        ),
        "confusion_matrix_test": plot_confusion_matrix(test, f"Test set · threshold {threshold:.2f}"),
    }
    return EvaluationResult(threshold, validation, validation_at_default, test, table, figures)


def comparison_table(result: EvaluationResult, beta: float) -> pd.DataFrame:
    """Validation at 0.5, validation at the tuned threshold, and test, side by side."""
    shown = ["roc_auc", "pr_auc", "precision", "recall", "f_beta", "accuracy", "tp", "fp", "fn", "tn"]
    rows = {
        "validation @ 0.50": result.validation_at_default,
        f"validation @ {result.threshold:.2f}": result.validation,
        f"test @ {result.threshold:.2f}": result.test,
    }
    table = pd.DataFrame(rows).T[shown].rename(columns={"f_beta": f"f{beta:g}"})
    return table.round(3).reset_index(names="split")
