# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Random Forest: many trees voting together
# MAGIC
# MAGIC **Pipeline position:** Raw CSV → Bronze → Silver → Features → **Model** → Gold
# MAGIC
# MAGIC | | |
# MAGIC |---|---|
# MAGIC | **Reads** | `silver.telco_model_input` |
# MAGIC | **Writes** | No tables: one MLflow run |
# MAGIC | **Runs as** | Task `train_random_forest` of the `churn-training` job, or on its own |
# MAGIC
# MAGIC Notebook 04 showed every evaluation step in detail. This notebook runs the same steps through shared helpers,
# MAGIC so it can focus on what is new: **decision trees and bagging**.

# COMMAND ----------

# MAGIC %md
# MAGIC | Question | Answer |
# MAGIC |---|---|
# MAGIC | **What?** | A Random Forest: a few hundred decision trees, each trained on a random sample of customers, whose votes are averaged. |
# MAGIC | **Why?** | Trees learn **combinations** on their own ("fiber *and* month-to-month *and* first year"), which Logistic Regression cannot. |
# MAGIC | **How does it work?** | See the next cell. |
# MAGIC | **Business problem** | Better ranking of at-risk customers, if interactions matter. Feature importance still shows what drives churn overall. |
# MAGIC | **Limitations** | No simple "this raised the odds by 2x" per feature. Importance says *how much* a feature is used, not *in which direction*. Bigger to store and slower to score than a linear model. |
# MAGIC | **Why this over alternatives?** | A single deep tree memorizes noise. A forest keeps the flexibility of trees but averages the noise away. It is robust and needs little tuning. |

# COMMAND ----------

# MAGIC %md
# MAGIC ### How a Random Forest works
# MAGIC
# MAGIC **1. A decision tree** asks yes/no questions, one after another: *"contract = Month-to-month?" → "tenure ≤ 12?" →
# MAGIC "internet = Fiber?"*. At each step it picks the question that best separates churners from stayers, measured by
# MAGIC **Gini impurity** (how mixed the group is; 0 = all one class). A leaf's churn share is its probability.
# MAGIC
# MAGIC **2. One tree overfits.** Grown deep enough, it can give every customer their own leaf: perfect on training rows,
# MAGIC poor on new ones. Small changes in the data produce a completely different tree (*high variance*).
# MAGIC
# MAGIC **3. Bagging** (*bootstrap aggregating*) fixes that. Each tree trains on a random sample of rows drawn with
# MAGIC replacement, and the forest **averages** the trees' probabilities. Individual trees' mistakes differ, so they
# MAGIC partly cancel out.
# MAGIC
# MAGIC **4. Feature subsampling.** At each split, a tree may only choose among a random subset of features (the square
# MAGIC root of the count: about 6 of 38). Otherwise every tree would start with "contract", and the trees would be too alike
# MAGIC to cancel each other's errors.
# MAGIC
# MAGIC **Hyperparameters we tune:** `numTrees` (more = steadier, slower) and `maxDepth` (deeper = more detail, more overfitting).
# MAGIC **No scaling needed:** a tree only asks "above or below this value?", so units do not matter.
# MAGIC Class weights work exactly as in notebook 04.

# COMMAND ----------

import os
import sys

SRC_PATH = os.path.abspath(os.path.join(os.getcwd(), "..", "src"))
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

# COMMAND ----------

# MAGIC %load_ext autoreload
# MAGIC %autoreload 2

# COMMAND ----------

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql import functions as F

from churn.evaluation.plots import plot_feature_weights
from churn.evaluation.report import comparison_table, evaluate_model
from churn.features.preprocessing import FEATURES_COL, build_preprocessing, feature_names
from churn.features.split import TEST, TRAIN, VALIDATION, split_frames
from churn.models.trainer import (
    PROBABILITY_COL,
    WEIGHT_COL,
    add_churn_probability,
    add_class_weight,
    balanced_class_weights,
    configure_ml_temp_dir,
    cross_validate,
    cv_results,
    log_run,
    log_spark_model,
    metrics_for_mlflow,
    set_experiment,
)
from churn.utils import get_logger, load_config
from churn.utils.delta import table_version

cfg = load_config()
log = get_logger("05_random_forest", cfg.log_level)

MODEL_INPUT_TABLE = cfg.table("silver_model_input")
FEATURES = cfg.section("features")
LABEL_COL, CATEGORICAL, NUMERIC = FEATURES["label_column"], FEATURES["categorical"], FEATURES["numeric"]
TRAINING = cfg.section("training")
RF_CONFIG = cfg.section("models")["random_forest"]
BETA = float(TRAINING["threshold_beta"])

mlflow.autolog(disable=True)  # we log exactly what we choose (see notebook 04)
configure_ml_temp_dir(cfg.spark_ml_tmp_dir)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Same data, same split, same class weights as notebook 04

# COMMAND ----------

data_version = table_version(spark, MODEL_INPUT_TABLE)
frames = split_frames(spark.table(MODEL_INPUT_TABLE), cfg.section("split")["column"])
weights = balanced_class_weights(frames[TRAIN], LABEL_COL)
train = add_class_weight(frames[TRAIN], LABEL_COL, weights).cache()
validation, test = frames[VALIDATION], frames[TEST]
train_rows, train_churners = train.agg(F.count(F.lit(1)), F.sum(LABEL_COL)).first()
print(f"Train rows {train_rows:,} ({train_churners / train_rows:.1%} churn) | weights {weights}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Build the forest and tune it with cross-validation
# MAGIC
# MAGIC Same shared preprocessing as notebook 04, but `scale_numeric=False`: trees do not need it.
# MAGIC 4 settings × 3 folds = 12 fits, scored on PR AUC.

# COMMAND ----------

rf = RandomForestClassifier(
    featuresCol=FEATURES_COL,
    labelCol=LABEL_COL,
    weightCol=WEIGHT_COL,
    featureSubsetStrategy="sqrt",  # feature subsampling at each split
    seed=cfg.seed,
)
pipeline = Pipeline(stages=[*build_preprocessing(CATEGORICAL, NUMERIC, scale_numeric=False), rf])
grid = (
    ParamGridBuilder()
    .addGrid(rf.numTrees, RF_CONFIG["grid"]["num_trees"])
    .addGrid(rf.maxDepth, RF_CONFIG["grid"]["max_depth"])
    .build()
)

cv_model = cross_validate(
    pipeline,
    grid,
    train,
    label_col=LABEL_COL,
    metric=TRAINING["cv_metric"],
    folds=TRAINING["cv_folds"],
    seed=cfg.seed,
    parallelism=TRAINING["cv_parallelism"],
)
results = cv_results(cv_model)
best_model = cv_model.bestModel
rf_model = best_model.stages[-1]
best_params = {"num_trees": rf_model.getOrDefault("numTrees"), "max_depth": rf_model.getOrDefault("maxDepth")}
print(f"Best: {best_params} | CV PR AUC {results.loc[0, 'cv_mean']:.4f} ± {results.loc[0, 'cv_std']:.4f}")
display(results.round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Threshold, validation and test
# MAGIC
# MAGIC Exactly the procedure from notebook 04: choose the threshold with the best F2 on validation, then score test once.

# COMMAND ----------

val_scored = add_churn_probability(best_model.transform(validation))
test_scored = add_churn_probability(best_model.transform(test))
result = evaluate_model(val_scored, test_scored, LABEL_COL, PROBABILITY_COL, BETA)

print(f"Threshold with the best F{BETA:g} on validation: {result.threshold:.2f}")
display(comparison_table(result, BETA))
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · What the forest relies on: feature importance
# MAGIC
# MAGIC **Concept: impurity-based importance.** Every time a feature is used for a split, it gets credit for how much it
# MAGIC reduced impurity. Credits are summed over all trees and scaled to add up to 1.
# MAGIC
# MAGIC Two cautions: importance has **no direction** (it does not say whether more tenure means more or less churn), and it
# MAGIC **favours numeric features**, which offer many possible split points. Compare with notebook 04's coefficients:
# MAGIC the same story (contract, tenure, internet type, charges) should appear.

# COMMAND ----------

names = feature_names(best_model, CATEGORICAL, NUMERIC)
importances = pd.DataFrame({"feature": names, "importance": rf_model.featureImportances.toArray()})
importances = importances.sort_values("importance", ascending=False).reset_index(drop=True)
fig_importance = plot_feature_weights(
    importances["feature"],
    importances["importance"],
    "Random Forest: 20 most important features",
    signed=False,
)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Record the run in MLflow
# MAGIC
# MAGIC Same experiment, same metric names as notebook 04, so notebook 07 can compare the runs side by side.

# COMMAND ----------

experiment_path = set_experiment(spark, cfg.section("mlflow")["experiment_name"])
# The model's own "prediction" column should use our threshold: class 1 when P(churn) >= threshold.
rf_model.setThresholds([1 - result.threshold, result.threshold])

run_id, model_uri = log_run(
    run_name="random_forest",
    params={
        "model_type": "random_forest",
        "data_table": MODEL_INPUT_TABLE,
        "data_version": data_version,
        "train_rows": train_rows,
        "num_features": len(names),
        "class_weight_stayer": round(weights[0], 4),
        "class_weight_churner": round(weights[1], 4),
        "cv_folds": TRAINING["cv_folds"],
        "cv_metric": TRAINING["cv_metric"],
        "grid_size": len(grid),
        **best_params,
        "threshold_beta": BETA,
        "decision_threshold": result.threshold,
        "seed": cfg.seed,
    },
    metrics={
        "cv_pr_auc": float(results.loc[0, "cv_mean"]),
        "cv_pr_auc_std": float(results.loc[0, "cv_std"]),
        **metrics_for_mlflow("val", result.validation, BETA),
        **metrics_for_mlflow("test", result.test, BETA),
    },
    tags={"model_type": "random_forest", "decision_threshold": f"{result.threshold:.2f}"},
    tables={
        "cv_results": results,
        "validation_thresholds": result.threshold_table,
        "feature_importance": importances,
    },
    figures={**result.figures, "feature_importance": fig_importance},
    log_model=lambda: log_spark_model(best_model, train.limit(100), [*CATEGORICAL, *NUMERIC]),
)
plt.close("all")
train.unpersist()

# COMMAND ----------

# MAGIC %md
# MAGIC **Next:** `06_xgboost`. The cell below prints a short summary of this run.

# COMMAND ----------

f_name = f"F{BETA:g}"
for split, m in [("validation", result.validation), ("test", result.test)]:
    print(
        f"{split:<10} @{result.threshold:.2f}: ROC AUC {m['roc_auc']:.3f} | PR AUC {m['pr_auc']:.3f} | "
        f"precision {m['precision']:.3f} | recall {m['recall']:.3f} | {f_name} {m['f_beta']:.3f}"
    )
print(f"best settings       : {best_params} | CV PR AUC {results.loc[0, 'cv_mean']:.4f}")
print("top 5 features      : " + ", ".join(importances["feature"].head(5)))
print(f"mlflow run          : {run_id} in {experiment_path}")
