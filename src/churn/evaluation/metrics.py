"""Classification metrics and decision-threshold tuning (shared by notebooks 04-07).

A model outputs a churn *probability*. A business needs a *decision*: contact
this customer or not. The threshold turns one into the other, and choosing it is
a business trade-off between missed churners and wasted retention offers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def f_beta(precision: float, recall: float, beta: float) -> float:
    """F-beta score: one number combining precision and recall; beta > 1 favours recall.

    F_beta = (1 + beta^2) * P * R / (beta^2 * P + R). beta = 1 is the familiar F1 (equal weight).
    beta = 2 (F2) treats recall as twice as important as precision: missing a churner hurts
    more than sending a retention offer to someone who would have stayed anyway.
    """
    denominator = beta**2 * precision + recall
    return 0.0 if denominator == 0 else (1 + beta**2) * precision * recall / denominator


def score_bins(scored: DataFrame, label_col: str, prob_col: str, steps: int = 100) -> pd.DataFrame:
    """Churners and stayers per probability bin [b/steps, (b+1)/steps). Returns at most `steps` rows.

    Spark does the heavy counting; only this tiny table comes back to Python, so threshold
    tuning costs the same for 1,000 or 100 million customers.
    """
    bin_col = F.least(F.floor(F.col(prob_col) * steps), F.lit(steps - 1))  # probability 1.0 joins the top bin
    return (
        scored.groupBy(bin_col.alias("bin"))
        .agg(F.sum(label_col).alias("positives"), F.count(F.lit(1)).alias("rows"))
        .toPandas()
    )


def threshold_table_from_bins(bins: pd.DataFrame, steps: int = 100, beta: float = 2.0) -> pd.DataFrame:
    """Confusion counts and metrics for every threshold b/steps, from binned counts (pure pandas).

    A customer is flagged when probability >= threshold, i.e. when their bin >= b. So the
    true positives at threshold b are all positives in bins b and above: a reverse cumulative sum.
    """
    counts = bins.set_index("bin")[["positives", "rows"]].reindex(range(steps), fill_value=0)
    positives = counts["positives"].to_numpy(dtype=float)
    negatives = (counts["rows"] - counts["positives"]).to_numpy(dtype=float)
    tp = positives[::-1].cumsum()[::-1]
    fp = negatives[::-1].cumsum()[::-1]
    total_pos, total_neg = positives.sum(), negatives.sum()
    flagged = tp + fp
    precision = np.divide(tp, flagged, out=np.full_like(tp, np.nan), where=flagged > 0)
    recall = tp / total_pos if total_pos else np.zeros_like(tp)
    table = pd.DataFrame(
        {
            "threshold": np.arange(steps) / steps,
            "tp": tp,
            "fp": fp,
            "fn": total_pos - tp,
            "tn": total_neg - fp,
            "precision": precision,
            "recall": recall,
            "fpr": fp / total_neg if total_neg else np.zeros_like(fp),
            "flagged_share": flagged / (total_pos + total_neg),
        }
    )
    table["f_beta"] = [
        f_beta(p, r, beta) if not np.isnan(p) else 0.0
        for p, r in zip(table["precision"], table["recall"], strict=True)
    ]
    return table


def threshold_table(
    scored: DataFrame, label_col: str, prob_col: str, steps: int = 100, beta: float = 2.0
) -> pd.DataFrame:
    """Metrics at every threshold 0.00, 0.01, ... 0.99 for a scored DataFrame."""
    return threshold_table_from_bins(score_bins(scored, label_col, prob_col, steps), steps, beta)


def best_threshold(table: pd.DataFrame) -> float:
    """Threshold with the highest F-beta in a threshold table."""
    return float(table.loc[table["f_beta"].idxmax(), "threshold"])


def evaluate(
    scored: DataFrame,
    label_col: str,
    prob_col: str,
    threshold: float,
    beta: float = 2.0,
    raw_prediction_col: str = "rawPrediction",
) -> dict[str, float]:
    """All the numbers we report for one model on one split, at one threshold.

    - roc_auc, pr_auc: ranking quality across *all* thresholds (threshold-free).
    - precision, recall, f1, f_beta, accuracy and the confusion counts: quality of the
      decisions at *this* threshold.
    """
    predicted = F.col(prob_col) >= threshold
    actual = F.col(label_col) == 1
    counts = scored.agg(
        F.sum((predicted & actual).cast("int")).alias("tp"),
        F.sum((predicted & ~actual).cast("int")).alias("fp"),
        F.sum((~predicted & actual).cast("int")).alias("fn"),
        F.sum((~predicted & ~actual).cast("int")).alias("tn"),
    ).first()
    tp, fp, fn, tn = (int(counts[k] or 0) for k in ("tp", "fp", "fn", "tn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    def auc(metric: str) -> float:
        evaluator = BinaryClassificationEvaluator(
            labelCol=label_col, rawPredictionCol=raw_prediction_col, metricName=metric
        )
        return float(evaluator.evaluate(scored))

    return {
        "roc_auc": auc("areaUnderROC"),
        "pr_auc": auc("areaUnderPR"),
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
        "precision": precision,
        "recall": recall,
        "f1": f_beta(precision, recall, 1.0),
        "f_beta": f_beta(precision, recall, beta),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
