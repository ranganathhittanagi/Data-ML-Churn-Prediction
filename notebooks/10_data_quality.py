# Databricks notebook source
# MAGIC %md
# MAGIC # 10 · Data quality checks for the ML steps
# MAGIC
# MAGIC Two small sets of checks, each guarding one ML step. The jobs run this notebook and set the `stage` widget:
# MAGIC
# MAGIC | `stage` | Job, and where it runs | Table checked | Protects |
# MAGIC |---|---|---|---|
# MAGIC | `training_data` | `churn-training`, after `03`, before the three models | `silver.telco_model_input` | Training: the models only learn from clean, correctly split data |
# MAGIC | `predictions` | `churn-inference`, after `09` | latest day of `gold.telco_churn_predictions` | Scoring: the retention team gets a complete, sensible list |
# MAGIC
# MAGIC To run it on its own, pick a `stage` in the widget at the top.

# COMMAND ----------

# MAGIC %md
# MAGIC | Question | Answer |
# MAGIC |---|---|
# MAGIC | **What?** | Run a few rules, save every result to `gold.telco_dq_results`, then fail the task if a **critical** rule failed. |
# MAGIC | **Why?** | A model trained on broken data still produces confident-looking scores. Nothing crashes, so nobody notices. A check turns that silent problem into a failed job run and an email. |
# MAGIC | **How?** | One Spark aggregation computes the numbers (rows, nulls, churn rate per split…). Each number is compared with a rule from `config.yaml` (`data_quality`). |
# MAGIC | **Limitations** | Rules only catch what someone thought to write down. They do not watch every feature's distribution drift over time. That is model monitoring (e.g. Databricks Lakehouse Monitoring). The predictions check runs *after* the write, so it alerts but does not block that day's rows. |
# MAGIC
# MAGIC **Two severities.**
# MAGIC - **critical**: the data is wrong for the model (a null feature, a label that is not 0/1, a probability above 1). The
# MAGIC   task fails, the tasks after it are skipped, and you get the failure email.
# MAGIC - **warning**: unusual but not wrong (the churn rate moved a lot). The job continues; the warning is saved and shown on
# MAGIC   the dashboard.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup

# COMMAND ----------

import os
import sys

SRC_PATH = os.path.abspath(os.path.join(os.getcwd(), "..", "src"))
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

# COMMAND ----------

# The jobs pass these as task parameters; by hand, choose them in the widgets at the top.
dbutils.widgets.dropdown("stage", "training_data", ["training_data", "predictions"], "What to check")
dbutils.widgets.text("job_run_id", "manual", "Job run ID")

# COMMAND ----------

from datetime import UTC, datetime
from functools import reduce

from pyspark.sql import functions as F

from churn.utils import get_logger, load_config
from churn.utils.delta import append_delta_table

cfg = load_config()
log = get_logger("10_data_quality", cfg.log_level)

STAGE = dbutils.widgets.get("stage")
JOB_RUN_ID = dbutils.widgets.get("job_run_id")
RULES = cfg.section("data_quality").get(STAGE, {})
FEATURES = cfg.section("features")
ID_COL, LABEL_COL = FEATURES["id_column"], FEATURES["label_column"]
FEATURE_COLS = [*FEATURES["categorical"], *FEATURES["numeric"]]
SPLIT_COL, SPLIT_FRACTIONS = cfg.section("split")["column"], cfg.section("split")["fractions"]
INFERENCE = cfg.section("inference")
RESULTS_TABLE = cfg.table("gold_dq_results")

CRITICAL, WARNING = "critical", "warning"
results = []  # one dict per check


def check(name: str, severity: str, passed: bool, expected: str, observed: str) -> None:
    """Record one check result."""
    results.append(
        {"check_name": name, "severity": severity, "passed": bool(passed), "expected": expected, "observed": observed}
    )


print(f"Checking '{STAGE}' (job run {JOB_RUN_ID})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Run the checks
# MAGIC
# MAGIC **Before training** (`training_data`), on `silver.telco_model_input`:
# MAGIC
# MAGIC | Check | Severity | Why it matters for the model |
# MAGIC |---|---|---|
# MAGIC | `enough_training_rows` | critical | Too few rows and the model memorizes noise instead of patterns |
# MAGIC | `no_missing_values` | critical | Spark ML stops on a null feature; a null label is a row with no right answer |
# MAGIC | `label_is_0_or_1` | critical | Any other value would teach the model a wrong answer |
# MAGIC | `split_shares` | critical | Train / validation / test must stay near 70 / 15 / 15, or the threshold and the comparison in 07 rest on too few rows |
# MAGIC | `churn_rate_in_every_split` | warning | Churn was 26.5% in every split. A big move means the data changed (the class balance the models were tuned for) or the split broke |
# MAGIC
# MAGIC **After scoring** (`predictions`), on the latest scoring date of `gold.telco_churn_predictions`:
# MAGIC
# MAGIC | Check | Severity | Why it matters for the business |
# MAGIC |---|---|---|
# MAGIC | `one_row_per_current_customer` | critical | Nobody missed, nobody counted twice on the contact list |
# MAGIC | `probability_between_0_and_1` | critical | Anything else means the model or the scoring code is broken |
# MAGIC | `every_risk_band_used` | warning | A model that suddenly puts everyone in one band has probably gone wrong |

# COMMAND ----------

if STAGE == "training_data":
    checked_table = cfg.table("silver_model_input")
    df = spark.table(checked_table)
    any_missing = reduce(lambda a, b: a | b, [F.col(c).isNull() for c in [*FEATURE_COLS, LABEL_COL, SPLIT_COL]])

    # One pass over the data: the numbers for every check, per split.
    per_split = {
        row[SPLIT_COL]: row.asDict()
        for row in df.groupBy(SPLIT_COL)
        .agg(
            F.count(F.lit(1)).alias("rows"),
            F.avg(LABEL_COL).alias("churn_rate"),
            F.sum(any_missing.cast("int")).alias("missing"),
            F.sum((~F.col(LABEL_COL).isin(0, 1)).cast("int")).alias("bad_labels"),
        )
        .collect()
    }
    total_rows = sum(s["rows"] for s in per_split.values())
    train_rows = per_split.get("train", {}).get("rows", 0)
    missing = sum(s["missing"] or 0 for s in per_split.values())
    bad_labels = sum(s["bad_labels"] or 0 for s in per_split.values())
    shares = {name: per_split.get(name, {}).get("rows", 0) / max(total_rows, 1) for name in SPLIT_FRACTIONS}
    rates = {name: per_split.get(name, {}).get("churn_rate") or 0.0 for name in SPLIT_FRACTIONS}
    tolerance = RULES["split_share_tolerance"]
    low, high = RULES["churn_rate_range"]

    check(
        "enough_training_rows",
        CRITICAL,
        train_rows >= RULES["min_train_rows"],
        f">= {RULES['min_train_rows']} training rows",
        f"{train_rows} training rows",
    )
    check("no_missing_values", CRITICAL, missing == 0, "no null feature, label or split", f"{missing} rows with a null")
    check("label_is_0_or_1", CRITICAL, bad_labels == 0, f"{LABEL_COL} is 0 or 1", f"{bad_labels} other values")
    check(
        "split_shares",
        CRITICAL,
        all(abs(shares[name] - target) <= tolerance for name, target in SPLIT_FRACTIONS.items()),
        f"each split within {tolerance * 100:g} points of {SPLIT_FRACTIONS}",
        ", ".join(f"{name} {share:.1%}" for name, share in shares.items()),
    )
    check(
        "churn_rate_in_every_split",
        WARNING,
        all(low <= rate <= high for rate in rates.values()),
        f"churn rate between {low:.0%} and {high:.0%} in each split",
        ", ".join(f"{name} {rate:.1%}" for name, rate in rates.items()),
    )

else:  # predictions
    checked_table = cfg.table("gold_predictions")
    predictions = spark.table(checked_table)
    latest_date = predictions.agg(F.max("scoring_date")).first()[0]
    todays = predictions.filter(F.col("scoring_date") == F.lit(latest_date))
    band_labels = [band["label"] for band in INFERENCE["risk_bands"]]
    current_customers = spark.table(cfg.table("silver_model_input")).filter(INFERENCE["customer_filter"]).count()

    m = (
        todays.agg(
            F.count(F.lit(1)).alias("rows"),
            F.countDistinct(ID_COL).alias("customers"),
            F.sum((~F.col("churn_probability").between(0, 1) | F.col("churn_probability").isNull()).cast("int"))
            .alias("bad_probabilities"),
            *[F.sum((F.col("risk_band") == label).cast("int")).alias(label) for label in band_labels],
        )
        .first()
        .asDict()
    )
    band_counts = {label: m[label] or 0 for label in band_labels}
    print(f"Latest scoring date: {latest_date}")

    check(
        "one_row_per_current_customer",
        CRITICAL,
        m["rows"] == m["customers"] == current_customers,
        f"{current_customers} rows, one per current customer",
        f"{m['rows']} rows for {m['customers']} customers",
    )
    check(
        "probability_between_0_and_1",
        CRITICAL,
        (m["bad_probabilities"] or 0) == 0,
        "0 <= churn_probability <= 1",
        f"{m['bad_probabilities'] or 0} outside",
    )
    check(
        "every_risk_band_used",
        WARNING,
        all(n > 0 for n in band_counts.values()),
        "at least 1 customer in each band",
        ", ".join(f"{label} {n}" for label, n in band_counts.items()),
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Save the results *before* deciding pass or fail
# MAGIC
# MAGIC If we raised the error first, a failed run would leave no record of *which* check failed. Saving first means every
# MAGIC run, good or bad, adds its rows to `gold.telco_dq_results` (appended, never replaced), which the dashboard reads.

# COMMAND ----------

results_df = spark.createDataFrame(
    results, "check_name string, severity string, passed boolean, expected string, observed string"
).select(
    F.lit(STAGE).alias("stage"),
    F.lit(checked_table).alias("table_name"),
    "*",
    F.lit(JOB_RUN_ID).alias("job_run_id"),
    F.lit(datetime.now(UTC)).cast("timestamp").alias("checked_at"),  # one timestamp per run
)
append_delta_table(
    results_df,
    RESULTS_TABLE,
    comment="Data quality results for the ML steps: one row per check per run (notebook 10).",
)
display(results_df)

# COMMAND ----------

# MAGIC %md
# MAGIC The cell below prints a short summary of this run. It runs before the gate, so it prints even when a check fails.

# COMMAND ----------

failed = [r["check_name"] for r in results if not r["passed"] and r["severity"] == CRITICAL]
warned = [r["check_name"] for r in results if not r["passed"] and r["severity"] == WARNING]

print("=== 10_data_quality summary ===")
print(f"stage / table : {STAGE} / {checked_table}")
print(f"job run       : {JOB_RUN_ID}")
print(f"checks        : {len(results)} run, {len(failed)} critical failed, {len(warned)} warnings")
for r in results:
    status = "PASS" if r["passed"] else ("FAIL" if r["severity"] == CRITICAL else "WARN")
    print(f"  [{status}] {r['check_name']:<30} observed {r['observed']}")
print(f"saved to      : {RESULTS_TABLE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · The gate
# MAGIC
# MAGIC Raising an error fails this task, so every task that depends on it is skipped. For example, models are not retrained
# MAGIC on broken training data, and yesterday's champion stays in place.

# COMMAND ----------

if failed:
    raise RuntimeError(f"Critical data quality checks failed: {failed}")
print(f"Gate passed for '{STAGE}'.")
