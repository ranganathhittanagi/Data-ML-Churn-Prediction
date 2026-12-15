"""Training plumbing shared by the three model notebooks (04 Logistic Regression, 05 Random Forest,
06 XGBoost): class weights, cross-validation, churn probabilities and MLflow logging.

The model-specific parts (the estimator, its hyperparameter grid, how to read it) stay in each
notebook, next to the explanation of how that model works.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence

import mlflow
import pandas as pd
from matplotlib.figure import Figure
from mlflow.models import infer_signature
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.ml.param import Param
from pyspark.ml.tuning import CrossValidator, CrossValidatorModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from churn.utils.logger import get_logger

log = get_logger(__name__)

PROBABILITY_COL = "p_churn"
WEIGHT_COL = "class_weight"


def configure_ml_temp_dir(path: str) -> None:
    """Point Spark ML and MLflow at a Unity Catalog Volume folder for temporary model files.

    Serverless and standard-access compute run Spark Connect, where Spark ML (SPARKML_TEMP_DFS_PATH)
    and MLflow's Spark flavor (MLFLOW_DFS_TMP) need a Volume path to save, log and load models.
    On a dedicated cluster the settings are harmless, so every model notebook simply sets them.
    """
    os.environ["SPARKML_TEMP_DFS_PATH"] = path
    os.environ["MLFLOW_DFS_TMP"] = path


def balanced_class_weights(df: DataFrame, label_col: str) -> dict[int, float]:
    """Weight per class so both classes carry equal total weight: n_rows / (n_classes * n_class_rows).

    With about 27% churners, each churner weighs about 1.9 and each stayer about 0.7, so during
    training, missing a churner costs roughly 2.8 times as much as a false alarm.
    Computed from training rows only: it is learned from data, like everything else.
    """
    counts = {int(r[label_col]): int(r["count"]) for r in df.groupBy(label_col).count().collect()}
    total = sum(counts.values())
    return {label: total / (len(counts) * n) for label, n in counts.items()}


def add_class_weight(
    df: DataFrame, label_col: str, weights: dict[int, float], weight_col: str = WEIGHT_COL
) -> DataFrame:
    """Add a per-row weight column for estimators that accept weightCol."""
    return df.withColumn(weight_col, F.when(F.col(label_col) == 1, weights[1]).otherwise(weights[0]))


def cross_validate(
    pipeline: Pipeline,
    grid: list[dict[Param, object]],
    train_df: DataFrame,
    label_col: str,
    metric: str,
    folds: int,
    seed: int,
    parallelism: int,
) -> CrossValidatorModel:
    """k-fold cross-validation over a hyperparameter grid, then a refit of the winner on all training rows.

    The whole pipeline (encoders and scaler included) is refit inside every fold, so no fold's
    held-out rows ever influence what the preprocessing learns.
    """
    evaluator = BinaryClassificationEvaluator(labelCol=label_col, metricName=metric)
    cv = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=grid,
        evaluator=evaluator,
        numFolds=folds,
        seed=seed,
        parallelism=parallelism,
    )
    log.info("Cross-validating %d settings x %d folds = %d fits", len(grid), folds, len(grid) * folds)
    return cv.fit(train_df)


def cv_results(cv_model: CrossValidatorModel) -> pd.DataFrame:
    """One row per hyperparameter setting: its values and the mean / std of the CV metric, best first."""
    rows = [
        {param.name: value for param, value in params.items()} | {"cv_mean": mean, "cv_std": std}
        for params, mean, std in zip(
            cv_model.getEstimatorParamMaps(), cv_model.avgMetrics, cv_model.stdMetrics, strict=True
        )
    ]
    return pd.DataFrame(rows).sort_values("cv_mean", ascending=False).reset_index(drop=True)


def add_churn_probability(scored: DataFrame, prob_col: str = PROBABILITY_COL) -> DataFrame:
    """Pull P(churn) out of Spark's probability vector [P(stay), P(churn)] into a plain column."""
    return scored.withColumn(prob_col, vector_to_array(F.col("probability"))[1])


def metrics_for_mlflow(prefix: str, metrics: dict[str, float], beta: float) -> dict[str, float]:
    """Prefix metric names with the split ("val_recall") and name F-beta by its beta ("val_f2")."""
    f_name = f"f{beta:g}"
    return {f"{prefix}_{f_name if key == 'f_beta' else key}": float(v) for key, v in metrics.items()}


def set_experiment(spark: SparkSession, name: str) -> str:
    """Use (or create) the MLflow experiment /Users/<current user>/<name> and return its path."""
    user = spark.sql("SELECT current_user()").first()[0]
    path = f"/Users/{user}/{name}"
    mlflow.set_experiment(path)
    return path


def log_spark_model(model: PipelineModel, sample: DataFrame, feature_cols: Sequence[str]) -> str:
    """Log a fitted pipeline to the active MLflow run with an input/output signature; return the model URI.

    The signature records the exact input columns and types. Unity Catalog refuses to register
    a model without one (notebook 08), and it documents what the model expects.
    """
    inputs = sample.select(*feature_cols)
    signature = infer_signature(inputs.toPandas(), model.transform(inputs).select("prediction").toPandas())
    info = mlflow.spark.log_model(model, artifact_path="model", signature=signature)
    return info.model_uri


def log_run(
    run_name: str,
    params: dict[str, object],
    metrics: dict[str, float],
    tags: dict[str, str],
    tables: dict[str, pd.DataFrame],
    figures: dict[str, Figure],
    log_model: Callable[[], str],
) -> tuple[str, str]:
    """Log one training run to the active experiment; return (run_id, model_uri).

    Notebook 04 does these steps one by one so you can see each; notebooks 05 and 06 call this.
    log_model is a small function that logs the fitted model and returns its URI, because a
    Spark pipeline and a scikit-learn pipeline are logged with different MLflow "flavors".
    """
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for name, table in tables.items():
            mlflow.log_text(table.to_csv(index=False), f"tables/{name}.csv")
        for name, figure in figures.items():
            mlflow.log_figure(figure, f"plots/{name}.png")
        model_uri = log_model()
        return run.info.run_id, model_uri
