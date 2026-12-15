"""Turn feature columns into the single vector column Spark ML models read (shared by notebooks 04-06).

Every stage here *learns* something from the data it is fit on (the list of
categories, or a column's mean and spread). That is why these stages go inside
the model's Pipeline and are fit on training rows only, never on the whole table.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from pyspark.ml import PipelineModel

if (
    TYPE_CHECKING
):  # type hints only (PySpark has no PipelineStage class; a stage is an Estimator or Transformer)
    from pyspark.ml.base import Estimator, Transformer
from pyspark.ml.feature import (
    OneHotEncoder,
    OneHotEncoderModel,
    StandardScaler,
    StringIndexer,
    StringIndexerModel,
    VectorAssembler,
)

FEATURES_COL = "features"
_UNKNOWN_LABEL = "__unknown"  # slot StringIndexer(handleInvalid="keep") reserves for unseen values


def build_preprocessing(
    categorical: Sequence[str],
    numeric: Sequence[str],
    scale_numeric: bool,
    features_col: str = FEATURES_COL,
) -> list[Estimator | Transformer]:
    """Stages that encode, (optionally) scale and assemble the features.

    1. StringIndexer: text -> number per category (most frequent = 0). handleInvalid="keep"
       sends a category never seen in training to a reserved "unknown" slot instead of failing,
       so scoring next month's customers cannot crash on a new payment method.
    2. OneHotEncoder: that number -> 0/1 indicator columns, one per category. dropLast removes
       the reserved "unknown" slot, so an unseen value becomes all zeros.
    3. StandardScaler (numeric columns only, when scale_numeric): (value - mean) / std dev.
       Needed for Logistic Regression, whose penalty treats all weights alike; trees do not care.
    4. VectorAssembler: everything -> one vector column.
    """
    indexed = [f"{c}__idx" for c in categorical]
    encoded = [f"{c}__ohe" for c in categorical]
    stages: list[Estimator | Transformer] = [
        StringIndexer(inputCols=list(categorical), outputCols=indexed, handleInvalid="keep"),
        OneHotEncoder(inputCols=indexed, outputCols=encoded, dropLast=True),
    ]
    if scale_numeric:
        stages += [
            VectorAssembler(inputCols=list(numeric), outputCol="numeric__vec"),
            StandardScaler(inputCol="numeric__vec", outputCol="numeric__scaled", withMean=True, withStd=True),
        ]
        numeric_inputs = ["numeric__scaled"]
    else:
        numeric_inputs = list(numeric)
    stages.append(VectorAssembler(inputCols=encoded + numeric_inputs, outputCol=features_col))
    return stages


def feature_names(model: PipelineModel, categorical: Sequence[str], numeric: Sequence[str]) -> list[str]:
    """Name every position of the assembled feature vector, e.g. "contract=Two year" or "tenure".

    Needed to read a model: coefficients and importances come back as a plain list of numbers
    in vector order. Sizes are read from the fitted encoder, so the names always match the vector.
    """
    indexer = next(s for s in model.stages if isinstance(s, StringIndexerModel))
    encoder = next(s for s in model.stages if isinstance(s, OneHotEncoderModel))
    keeps_unknown = indexer.getHandleInvalid() == "keep"
    names: list[str] = []
    for column, labels, size in zip(categorical, indexer.labelsArray, encoder.categorySizes, strict=True):
        slots = list(labels) + ([_UNKNOWN_LABEL] if keeps_unknown else [])
        width = size - 1 if encoder.getDropLast() else size
        names.extend(f"{column}={label}" for label in slots[:width])
    return names + list(numeric)
