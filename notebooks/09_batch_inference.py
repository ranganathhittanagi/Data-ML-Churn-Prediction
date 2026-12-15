# Databricks notebook source
# MAGIC %md
# MAGIC # 09 · Batch inference: score customers into Gold
# MAGIC
# MAGIC **Pipeline position:** Raw CSV → Bronze → Silver → Features → Model → Registry → **Gold predictions**
# MAGIC
# MAGIC | | |
# MAGIC |---|---|
# MAGIC | **Reads** | The model behind the `champion` alias, and `silver.telco_model_input` |
# MAGIC | **Writes** | Today's rows of `gold.telco_churn_predictions` |
# MAGIC | **Runs as** | Task `batch_inference` of the `churn-inference` job, or on its own |
# MAGIC
# MAGIC Re-running on the same day replaces that day's rows; earlier days are kept as history.

# COMMAND ----------

# MAGIC %pip install --quiet "xgboost>=2.1,<4" "scikit-learn>=1.4,<2"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC | Question | Answer |
# MAGIC |---|---|
# MAGIC | **What?** | Load whichever model the `champion` alias points to, score every current customer, and save a churn probability, a yes/no flag and a risk band per customer. |
# MAGIC | **Why?** | This is the step the business uses: a daily or monthly list of who to contact first. |
# MAGIC | **How?** | Load by alias, so promoting or rolling back a model (notebook 08) needs no code change here. A Spark model scores in parallel across the cluster; a scikit-learn model scores on the driver, which is fine for thousands of rows. (The first cell installs XGBoost in case the champion uses it.) |
# MAGIC | **Business problem** | The retention team works the **High** band first, then **Medium**, within its budget. |
# MAGIC | **Limitations** | This dataset is a single snapshot, so we score the same customers the model learned from. In production you would score *new* data each month, and compare predictions with what actually happened to monitor the model. Also, scores from class-weighted models run high: treat them as a ranking, not as exact chances. |
# MAGIC | **Why batch?** | Churn builds up over weeks, so a scheduled batch is cheaper and simpler than a real-time service. |
# MAGIC
# MAGIC **Who is scored?** Customers who are still with us (`churn = 0`). Those who already left cannot be retained.

# COMMAND ----------

import os
import sys

SRC_PATH = os.path.abspath(os.path.join(os.getcwd(), "..", "src"))
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

# COMMAND ----------

import mlflow
from mlflow import MlflowClient
from pyspark.sql import functions as F

from churn.models.trainer import PROBABILITY_COL, add_churn_probability, configure_ml_temp_dir
from churn.utils import get_logger, load_config
from churn.utils.delta import table_version, write_delta_replace_where

cfg = load_config()
log = get_logger("09_batch_inference", cfg.log_level)

FEATURES = cfg.section("features")
ID_COL, FEATURE_COLS = FEATURES["id_column"], [*FEATURES["categorical"], *FEATURES["numeric"]]
REGISTRY = cfg.section("registry")
MODEL_NAME = f"{cfg.schema(REGISTRY['layer'])}.{REGISTRY['model_name']}"
ALIAS = REGISTRY["alias"]
INFERENCE = cfg.section("inference")
INPUT_TABLE = cfg.table("silver_model_input")
PREDICTIONS_TABLE = cfg.table("gold_predictions")

mlflow.set_registry_uri("databricks-uc")
configure_ml_temp_dir(cfg.spark_ml_tmp_dir)  # needed to load Spark models on serverless

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Load the champion by its alias

# COMMAND ----------

client = MlflowClient()
champion = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
threshold = float(champion.tags["decision_threshold"])
model_type = champion.tags.get("model_type", "unknown")
model_uri = f"models:/{MODEL_NAME}@{ALIAS}"
flavors = mlflow.models.get_model_info(model_uri).flavors
print(f"{model_uri} -> version {champion.version} ({model_type}), threshold {threshold:.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Score the current customers
# MAGIC
# MAGIC The model includes its own preprocessing (encoding, scaling), so it takes the Silver feature columns as they are.

# COMMAND ----------

customers = spark.table(INPUT_TABLE).filter(INFERENCE["customer_filter"]).select(ID_COL, *FEATURE_COLS)

if "spark" in flavors:  # Logistic Regression or Random Forest: scores in parallel on the cluster
    model = mlflow.spark.load_model(model_uri)
    scored = add_churn_probability(model.transform(customers)).select(ID_COL, PROBABILITY_COL)
else:  # XGBoost (scikit-learn pipeline): scores on the driver
    model = mlflow.sklearn.load_model(model_uri)
    customers_pdf = customers.toPandas()
    customers_pdf[PROBABILITY_COL] = model.predict_proba(customers_pdf[FEATURE_COLS])[:, 1]
    scored = spark.createDataFrame(customers_pdf[[ID_COL, PROBABILITY_COL]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Flag and band each customer
# MAGIC
# MAGIC - **`predicted_churn`** = 1 when the score is at or above the champion's decision threshold (from its version tag).
# MAGIC - **`risk_band`** groups scores for the business: **High** ≥ 0.70, **Medium** ≥ 0.40, **Low** below (from config).
# MAGIC   Bands make a long ranked list easy to act on and easy to count on a dashboard.

# COMMAND ----------

bands = sorted(INFERENCE["risk_bands"], key=lambda band: band["min"], reverse=True)
score = F.col(PROBABILITY_COL)
risk_band = F.when(score >= bands[0]["min"], bands[0]["label"])
for band in bands[1:]:
    risk_band = risk_band.when(score >= band["min"], band["label"])

scoring_date = spark.sql("SELECT current_date()").first()[0]
predictions = scored.select(
    F.col(ID_COL),
    F.round(score, 4).alias("churn_probability"),
    (score >= threshold).cast("int").alias("predicted_churn"),
    risk_band.alias("risk_band"),
    F.lit(MODEL_NAME).alias("model_name"),
    F.lit(int(champion.version)).alias("model_version"),
    F.lit(model_type).alias("model_type"),
    F.lit(threshold).alias("decision_threshold"),
    F.lit(scoring_date).alias("scoring_date"),
    F.current_timestamp().alias("scored_at"),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Write today's predictions to Gold

# COMMAND ----------

written = write_delta_replace_where(
    predictions,
    PREDICTIONS_TABLE,
    condition=f"scoring_date = '{scoring_date}'",
    comment="Churn score, flag and risk band per current customer and scoring date, from the champion model.",
)
todays = spark.table(PREDICTIONS_TABLE).filter(F.col("scoring_date") == F.lit(scoring_date))
display(todays.orderBy(F.desc("churn_probability")).limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **That completes the pipeline.** The `churn-training` and `churn-inference` jobs chain these notebooks, and the
# MAGIC AI/BI dashboard reads the Gold tables.
# MAGIC
# MAGIC The cell below prints a short summary of this run.

# COMMAND ----------

band_counts = {
    row["risk_band"]: (row["customers"], row["avg_score"])
    for row in todays.groupBy("risk_band")
    .agg(F.count(F.lit(1)).alias("customers"), F.round(F.avg("churn_probability"), 3).alias("avg_score"))
    .collect()
}
flagged = todays.agg(F.sum("predicted_churn")).first()[0]

print("=== 09_batch_inference summary ===")
print(f"model               : {MODEL_NAME} v{champion.version} ({model_type}), threshold {threshold:.2f}")
print(f"customers scored    : {written} on {scoring_date}")
print(f"flagged to contact  : {flagged} ({flagged / written:.1%})")
for band in bands:
    customers_in_band, avg_score = band_counts.get(band["label"], (0, 0.0))
    print(f"risk band {band['label']:<10}: {customers_in_band:>5} customers, average score {avg_score:.3f}")
print(f"table               : {PREDICTIONS_TABLE} (version {table_version(spark, PREDICTIONS_TABLE)})")
