"""The train / validation / test split: assigned once in notebook 03, read by notebooks 04-07.

Storing the split as a column (instead of calling randomSplit in every
training notebook) guarantees that every model is trained, tuned and tested on
exactly the same customers, so their scores can be compared fairly.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

TRAIN, VALIDATION, TEST = "train", "validation", "test"
SPLIT_NAMES: tuple[str, ...] = (TRAIN, VALIDATION, TEST)


def validate_fractions(fractions: dict[str, float]) -> None:
    """Fractions must name exactly train, validation and test, each > 0, summing to 1."""
    if set(fractions) != set(SPLIT_NAMES):
        raise ValueError(f"split fractions must have keys {SPLIT_NAMES}, got {sorted(fractions)}")
    if any(f <= 0 for f in fractions.values()):
        raise ValueError(f"every split fraction must be > 0, got {fractions}")
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1, got {sum(fractions.values())}")


def assign_split(
    df: DataFrame,
    label_col: str,
    id_col: str,
    fractions: dict[str, float],
    seed: int,
    split_col: str = "split",
) -> DataFrame:
    """Add a column naming each row's split, stratified by the label.

    How it works, per label value (churners and stayers separately):
      1. Shuffle the rows by a hash of the customer ID mixed with the seed.
      2. Number them 0..n-1 in that order and turn that into a position in [0, 1).
      3. The first 70% of positions become train, the next 15% validation,
         the rest test.
    Because each class is cut separately, every split gets the same churn rate.

    Why a hash of the ID and not rand(seed)? rand() depends on how Spark happens
    to partition the data, so the same seed can give a different split on a
    different cluster. A hash of the ID gives the same order everywhere.
    """
    validate_fractions(fractions)
    train_end = fractions[TRAIN]
    validation_end = train_end + fractions[VALIDATION]

    shuffle_key = F.xxhash64(F.col(id_col), F.lit(seed))
    in_class_order = Window.partitionBy(label_col).orderBy(shuffle_key, F.col(id_col))
    whole_class = Window.partitionBy(label_col)
    position = (F.row_number().over(in_class_order) - 1) / F.count(F.lit(1)).over(whole_class)

    return df.withColumn(
        split_col,
        F.when(position < train_end, F.lit(TRAIN))
        .when(position < validation_end, F.lit(VALIDATION))
        .otherwise(F.lit(TEST)),
    )


def split_summary(df: DataFrame, label_col: str, split_col: str = "split") -> DataFrame:
    """Rows, share of all rows, churners and churn rate per split, in train/validation/test order."""
    total = df.count()
    display_order = F.when(F.col(split_col) == TRAIN, 0).when(F.col(split_col) == VALIDATION, 1).otherwise(2)
    return (
        df.groupBy(split_col)
        .agg(F.count(F.lit(1)).alias("rows"), F.sum(label_col).alias("churners"))
        .withColumn("share", F.round(F.col("rows") / F.lit(total), 3))
        .withColumn("churn_rate", F.round(F.col("churners") / F.col("rows"), 3))
        .orderBy(display_order)
    )


def split_frames(df: DataFrame, split_col: str = "split") -> dict[str, DataFrame]:
    """Return {"train": ..., "validation": ..., "test": ...} from a table with a split column."""
    return {name: df.filter(F.col(split_col) == name).drop(split_col) for name in SPLIT_NAMES}
