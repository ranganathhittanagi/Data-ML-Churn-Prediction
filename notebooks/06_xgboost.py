# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · XGBoost: trees that fix each other's mistakes
# MAGIC
# MAGIC **Pipeline position:** Raw CSV → Bronze → Silver → Features → **Model** → Gold
# MAGIC
# MAGIC | | |
# MAGIC |---|---|
# MAGIC | **Reads** | `silver.telco_model_input` |
# MAGIC | **Writes** | No tables: one MLflow run |
# MAGIC | **Runs as** | Task `train_xgboost` of the `churn-training` job, or on its own |
# MAGIC
# MAGIC The first cell installs `xgboost` and `scikit-learn` in case the compute does not have them, then restarts Python.

# COMMAND ----------

# MAGIC %pip install --quiet "xgboost>=2.1,<4" "scikit-learn>=1.4,<2"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC | Question | Answer |
# MAGIC |---|---|
# MAGIC | **What?** | Gradient-boosted trees with XGBoost: hundreds of small trees added **one after another**, each correcting the errors of all the trees before it. |
# MAGIC | **Why?** | Boosting is usually the most accurate method for tables of business data like ours. |
# MAGIC | **How does it work?** | See the next cell. |
# MAGIC | **Business problem** | The sharpest ranking of at-risk customers, if the extra accuracy over notebooks 04 and 05 is real. |
# MAGIC | **Limitations** | More settings to tune, easier to overfit than a forest, and the hardest of the three to explain. |
# MAGIC | **Why this over alternatives?** | A forest's trees are independent, so they cannot learn from each other's mistakes. Boosting can. XGBoost adds regularization and speed on top. |
# MAGIC
# MAGIC **Why scikit-learn here instead of Spark?** 4,931 training rows fit easily in one machine's memory, and the
# MAGIC single-machine `xgboost` package works on every Databricks compute type. For millions of rows, `xgboost.spark` spreads
# MAGIC the same algorithm across a cluster. The concepts, the split and the evaluation are identical, so the comparison is fair.

# COMMAND ----------

# MAGIC %md
# MAGIC ### How boosting works
# MAGIC
# MAGIC **1. Start with a guess:** every customer gets the overall churn log-odds.
# MAGIC
# MAGIC **2. Look at the errors.** For each customer, how far is the prediction from the truth, and in which direction?
# MAGIC Mathematically this is the **gradient** of the log loss from notebook 04: the direction that reduces the loss fastest.
# MAGIC
# MAGIC **3. Fit a small tree to those errors**, so it learns *where the current model is wrong*, for example "fiber
# MAGIC customers in their first year are under-predicted".
# MAGIC
# MAGIC **4. Add a fraction of that tree** to the model. The fraction is the **learning rate** (0.05 = only 5% of each
# MAGIC correction). Small steps need more trees, but generalize better.
# MAGIC
# MAGIC **5. Repeat** for `n_estimators` trees. Each one fixes what the others still get wrong: *sequential error correction*.
# MAGIC
# MAGIC | | Random Forest (05) | Boosting (06) |
# MAGIC |---|---|---|
# MAGIC | Trees are built | Independently, in parallel | One after another |
# MAGIC | Each tree is | Deep, on a random sample | Shallow, aimed at the remaining errors |
# MAGIC | Mainly reduces | Variance (noise) | Bias (systematic error) |
# MAGIC | Main overfitting risk | Low | Too many trees or too high a learning rate |
# MAGIC
# MAGIC **XGBoost's guards against overfitting:** shallow trees (`max_depth`), a penalty on leaf values (`reg_lambda`), and
# MAGIC random row and column sampling for each tree (`subsample`, `colsample_bytree` = 0.8).
# MAGIC
# MAGIC **Class imbalance:** `scale_pos_weight` = stayers ÷ churners ≈ 2.8, the same ratio as notebook 04's class weights.

# COMMAND ----------

import os
import sys

SRC_PATH = os.path.abspath(os.path.join(os.getcwd(), "..", "src"))
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

# COMMAND ----------

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from churn.evaluation.plots import plot_feature_weights
from churn.evaluation.report import comparison_table, evaluate_model
from churn.features.split import TEST, TRAIN, VALIDATION, split_frames
from churn.models.trainer import PROBABILITY_COL, log_run, metrics_for_mlflow, set_experiment
from churn.utils import get_logger, load_config
from churn.utils.delta import table_version

cfg = load_config()
log = get_logger("06_xgboost", cfg.log_level)

MODEL_INPUT_TABLE = cfg.table("silver_model_input")
FEATURES = cfg.section("features")
LABEL_COL, CATEGORICAL, NUMERIC = FEATURES["label_column"], FEATURES["categorical"], FEATURES["numeric"]
FEATURE_COLS = [*CATEGORICAL, *NUMERIC]
TRAINING = cfg.section("training")
XGB_CONFIG = cfg.section("models")["xgboost"]
BETA = float(TRAINING["threshold_beta"])

mlflow.autolog(disable=True)  # we log exactly what we choose (see notebook 04)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Same split as notebooks 04 and 05, brought into pandas
# MAGIC
# MAGIC `toPandas()` copies a Spark table into the driver's memory. Fine for 7,043 rows; never do it with a huge table.

# COMMAND ----------

data_version = table_version(spark, MODEL_INPUT_TABLE)
frames = split_frames(spark.table(MODEL_INPUT_TABLE), cfg.section("split")["column"])
train_pdf, val_pdf, test_pdf = (frames[name].toPandas() for name in (TRAIN, VALIDATION, TEST))

churners = int(train_pdf[LABEL_COL].sum())
scale_pos_weight = (len(train_pdf) - churners) / churners  # learned from training rows only
print(f"Rows train {len(train_pdf):,} | validation {len(val_pdf):,} | test {len(test_pdf):,}")
print(f"scale_pos_weight = stayers / churners = {scale_pos_weight:.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Pipeline and cross-validation
# MAGIC
# MAGIC The scikit-learn pipeline mirrors the Spark one: one-hot encode the text columns (unseen categories become all
# MAGIC zeros), pass numbers through unscaled (trees do not need scaling), then the model. `GridSearchCV` refits the whole
# MAGIC pipeline in each fold, so there is no leakage. 8 settings × 3 folds = 24 fits, scored on average precision
# MAGIC (scikit-learn's name for PR AUC). Stratified folds keep the churn rate equal in each fold.

# COMMAND ----------

preprocess = ColumnTransformer(
    [("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
    remainder="passthrough",  # numeric columns, unchanged
    sparse_threshold=0,  # dense output: XGBoost would read a sparse matrix's zeros as "missing"
)
xgb = XGBClassifier(
    objective="binary:logistic",
    tree_method="hist",
    scale_pos_weight=scale_pos_weight,
    random_state=cfg.seed,
    n_jobs=-1,
    **XGB_CONFIG["fixed"],
)
pipeline = Pipeline([("preprocess", preprocess), ("model", xgb)])

search = GridSearchCV(
    pipeline,
    param_grid={f"model__{name}": values for name, values in XGB_CONFIG["grid"].items()},
    scoring="average_precision",
    cv=StratifiedKFold(n_splits=TRAINING["cv_folds"], shuffle=True, random_state=cfg.seed),
    refit=True,  # retrain the winner on all training rows
)
search.fit(train_pdf[FEATURE_COLS], train_pdf[LABEL_COL])

results = (
    pd.DataFrame(search.cv_results_)
    .rename(columns={"mean_test_score": "cv_mean", "std_test_score": "cv_std"})
    .sort_values("cv_mean", ascending=False)
    .reset_index(drop=True)
)
results = results[[c for c in results.columns if c.startswith("param_")] + ["cv_mean", "cv_std"]]
best_model = search.best_estimator_
best_params = {name.removeprefix("model__"): value for name, value in search.best_params_.items()}
print(f"Best: {best_params} | CV PR AUC {results.loc[0, 'cv_mean']:.4f} ± {results.loc[0, 'cv_std']:.4f}")
display(results.round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Threshold, validation and test
# MAGIC
# MAGIC The probabilities go back into small Spark DataFrames so the **same** evaluation code as notebooks 04 and 05 scores
# MAGIC them. XGBoost has no `rawPrediction` column, so the AUCs rank customers by the probability itself (same ranking).

# COMMAND ----------

def scored(pdf: pd.DataFrame):
    """Label and P(churn) for one split, as a Spark DataFrame."""
    probabilities = best_model.predict_proba(pdf[FEATURE_COLS])[:, 1].astype("float64")
    return spark.createDataFrame(
        pd.DataFrame({LABEL_COL: pdf[LABEL_COL].astype(int), PROBABILITY_COL: probabilities})
    )

result = evaluate_model(
    scored(val_pdf), scored(test_pdf), LABEL_COL, PROBABILITY_COL, BETA, raw_prediction_col=PROBABILITY_COL
)
print(f"Threshold with the best F{BETA:g} on validation: {result.threshold:.2f}")
display(comparison_table(result, BETA))
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Feature importance
# MAGIC
# MAGIC XGBoost's default importance is **gain**: how much a feature's splits improved the model, on average. Like the
# MAGIC forest's importance, it has no direction. Does boosting rely on the same drivers as notebooks 04 and 05?

# COMMAND ----------

encoder = best_model.named_steps["preprocess"].named_transformers_["categorical"]
names = [
    f"{c}={v}" for c, values in zip(CATEGORICAL, encoder.categories_, strict=True) for v in values
] + NUMERIC
importances = pd.DataFrame(
    {"feature": names, "importance": best_model.named_steps["model"].feature_importances_}
)
importances = importances.sort_values("importance", ascending=False).reset_index(drop=True)
fig_importance = plot_feature_weights(
    importances["feature"],
    importances["importance"],
    "XGBoost: 20 most important features (gain)",
    signed=False,
)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Record the run in MLflow
# MAGIC
# MAGIC A scikit-learn pipeline is logged with MLflow's **sklearn flavor**. `pyfunc_predict_fn="predict_proba"` makes the
# MAGIC generic MLflow interface return probabilities, which is what batch scoring (notebook 09) needs.

# COMMAND ----------


def log_sklearn_model() -> str:
    sample = train_pdf[FEATURE_COLS].head(100)
    signature = infer_signature(sample, best_model.predict_proba(sample))
    info = mlflow.sklearn.log_model(
        best_model,
        artifact_path="model",
        signature=signature,
        pyfunc_predict_fn="predict_proba",
        serialization_format="cloudpickle",  # understood by every MLflow 3.x; newer versions default to skops
    )
    return info.model_uri


experiment_path = set_experiment(spark, cfg.section("mlflow")["experiment_name"])
run_id, model_uri = log_run(
    run_name="xgboost",
    params={
        "model_type": "xgboost",
        "data_table": MODEL_INPUT_TABLE,
        "data_version": data_version,
        "train_rows": len(train_pdf),
        "num_features": len(names),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "cv_folds": TRAINING["cv_folds"],
        "cv_metric": "average_precision",
        "grid_size": len(results),
        **best_params,
        **XGB_CONFIG["fixed"],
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
    tags={"model_type": "xgboost", "decision_threshold": f"{result.threshold:.2f}"},
    tables={
        "cv_results": results.astype({c: str for c in results.columns if c.startswith("param_")}),
        "validation_thresholds": result.threshold_table,
        "feature_importance": importances,
    },
    figures={**result.figures, "feature_importance": fig_importance},
    log_model=log_sklearn_model,
)
plt.close("all")

# COMMAND ----------

# MAGIC %md
# MAGIC **Next:** `07_model_comparison`. The cell below prints a short summary of this run.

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
