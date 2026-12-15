"""Row-level feature engineering shared by exploration (02) and preparation (03).

Every function here looks at one customer row at a time and never at other
rows. That matters for ML: a feature computed from the whole dataset (say, a
column mean) would leak information from the test rows into training. Row-level
features are safe to compute before the train/test split.
"""

from __future__ import annotations

from typing import Any

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F


def validate_tenure_groups(groups: list[dict[str, Any]]) -> None:
    """Check bucket config: ascending upper bounds; only the last may be open-ended (max: null)."""
    if not groups:
        raise ValueError("tenure_groups must contain at least one bucket")
    bounds = [g.get("max") for g in groups]
    if any(b is None for b in bounds[:-1]):
        raise ValueError("Only the last tenure group may have max: null")
    closed = [b for b in bounds if b is not None]
    if closed != sorted(closed) or len(set(closed)) != len(closed):
        raise ValueError(f"tenure_groups upper bounds must be strictly ascending, got {bounds}")


def tenure_group_expr(groups: list[dict[str, Any]], tenure_col: str = "tenure") -> Column:
    """Build a CASE WHEN expression that maps tenure (months) to a bucket label.

    Buckets turn a number into a category. Churn risk is not a straight line
    over tenure: it falls steeply in the first year, then flattens. A bucket
    lets a linear model like Logistic Regression give each stage its own weight.
    """
    validate_tenure_groups(groups)
    tenure = F.col(tenure_col)
    expr = F.when(tenure.isNull(), F.lit(None).cast("string"))
    for group in groups:
        condition = tenure <= group["max"] if group.get("max") is not None else F.lit(True)
        expr = expr.when(condition, F.lit(group["label"]))
    return expr


def add_tenure_group(
    df: DataFrame,
    groups: list[dict[str, Any]],
    tenure_col: str = "tenure",
    output_col: str = "tenure_group",
) -> DataFrame:
    """Add a tenure bucket column (see tenure_group_expr)."""
    return df.withColumn(output_col, tenure_group_expr(groups, tenure_col))
