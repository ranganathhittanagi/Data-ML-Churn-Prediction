# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Model comparison: which model should the business use?
# MAGIC
# MAGIC **Pipeline position:** Raw CSV → Bronze → Silver → Features → **Model selection** → Gold
# MAGIC
# MAGIC | | |
# MAGIC |---|---|
# MAGIC | **Reads** | The latest MLflow run of each model (notebooks 04, 05 and 06) |
# MAGIC | **Writes** | `gold.telco_model_metrics`, overwritten on every run |
# MAGIC | **Runs as** | Task `compare_models` of the `churn-training` job, or on its own |
# MAGIC
# MAGIC | Question | Answer |
# MAGIC |---|---|
# MAGIC | **What?** | Put the latest run of each model side by side, pick a **champion**, and save the comparison as a Gold table for the dashboard. |
# MAGIC | **Why?** | One fair comparison (same rows, same metrics, same rules) instead of eyeballing three notebooks. |
# MAGIC | **How?** | MLflow's `search_runs` returns every run's parameters and metrics as a table. |
# MAGIC | **Business problem** | Choosing the model that catches the most churners for a sensible number of offers, in money terms. |
# MAGIC | **Limitations** | 1,056 validation customers: differences of about 0.01 are within noise. The money figures are illustrative. |
# MAGIC | **Why this rule?** | The champion is chosen on **validation F2**, the business goal we tuned for. Test scores are shown but **never used to choose**: picking by test score would turn the test set into another validation set. |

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
from pyspark.sql import functions as F

from churn.evaluation.plots import INK, INK_2, SURFACE, style_axes
from churn.models.trainer import set_experiment
from churn.utils import get_logger, load_config
from churn.utils.delta import write_delta_table

cfg = load_config()
log = get_logger("07_model_comparison", cfg.log_level)

METRICS_TABLE = cfg.table("gold_model_metrics")
BUSINESS = cfg.section("business")
F_NAME = f"f{float(cfg.section('training')['threshold_beta']):g}"  # "f2"
MODEL_TYPES = ["logistic_regression", "random_forest", "xgboost"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Collect the latest finished run of each model

# COMMAND ----------

experiment_path = set_experiment(spark, cfg.section("mlflow")["experiment_name"])
runs = mlflow.search_runs(
    experiment_names=[experiment_path],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["attributes.start_time DESC"],
)
runs = runs[runs["tags.model_type"].isin(MODEL_TYPES)].drop_duplicates("tags.model_type")  # newest per model
missing = sorted(set(MODEL_TYPES) - set(runs["tags.model_type"]))
if missing:
    raise RuntimeError(f"No finished MLflow run for {missing}. Run those notebooks (04-06) first.")

metric_names = ["cv_pr_auc"] + [
    f"{split}_{m}"
    for split in ("val", "test")
    for m in ("roc_auc", "pr_auc", "precision", "recall", F_NAME, "accuracy", "tp", "fp", "fn", "tn")
]
comparison = pd.DataFrame(
    {
        "model_type": runs["tags.model_type"],
        "run_id": runs["run_id"],
        "decision_threshold": runs["params.decision_threshold"].astype(float),
        **{name: runs[f"metrics.{name}"].astype(float) for name in metric_names},
    }
).reset_index(drop=True)
count_columns = [c for c in comparison.columns if c.endswith(("_tp", "_fp", "_fn", "_tn"))]
comparison[count_columns] = comparison[count_columns].round().astype("int64")  # counts are whole numbers
display(comparison.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Compare in money terms
# MAGIC
# MAGIC **Concept: the cost of each kind of mistake.** Recall and precision become concrete once each outcome has a price.
# MAGIC With the illustrative figures from `config.yaml`:
# MAGIC - every **missed churner** (false negative) costs the revenue they take with them;
# MAGIC - every **flagged customer** (true or false positive) costs one retention offer.
# MAGIC
# MAGIC `cost = missed churners × missed_churner_cost + flagged customers × retention_offer_cost`
# MAGIC
# MAGIC "Do nothing" means no model and no offers: every churner is missed. The simplification here: every contacted churner
# MAGIC stays. Real retention rates are lower, so treat the savings as an upper bound. The ratio of the two costs is what
# MAGIC justified favouring recall (F2) in the first place.

# COMMAND ----------

missed_cost, offer_cost = BUSINESS["missed_churner_cost"], BUSINESS["retention_offer_cost"]
comparison["val_cost"] = (
    comparison["val_fn"] * missed_cost + (comparison["val_tp"] + comparison["val_fp"]) * offer_cost
)
do_nothing_cost = float((comparison.loc[0, "val_tp"] + comparison.loc[0, "val_fn"]) * missed_cost)
comparison["val_savings_vs_doing_nothing"] = do_nothing_cost - comparison["val_cost"]

money = comparison[["model_type", "val_tp", "val_fp", "val_fn", "val_cost", "val_savings_vs_doing_nothing"]]
print(f"Validation set: doing nothing would cost ${do_nothing_cost:,.0f}")
display(money)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Choose the champion
# MAGIC
# MAGIC Highest **validation F2**; if two are tied, the higher validation PR AUC wins.
# MAGIC Then read the chart: if the bars are within about 0.01, the simplest model (Logistic Regression) is a perfectly
# MAGIC defensible choice too, because it is the easiest to explain.

# COMMAND ----------

comparison = comparison.sort_values([f"val_{F_NAME}", "val_pr_auc"], ascending=False).reset_index(drop=True)
comparison["is_champion"] = comparison.index == 0
champion = comparison.iloc[0]
print(f"Champion: {champion['model_type']} (validation {F_NAME.upper()} {champion[f'val_{F_NAME}']:.3f})")

shown = {
    "val_pr_auc": "PR AUC",
    "val_recall": "Recall",
    "val_precision": "Precision",
    f"val_{F_NAME}": F_NAME.upper(),
}
fig, axes = plt.subplots(1, len(shown), figsize=(13, 2.8), facecolor=SURFACE, sharey=True)
for ax, (column, title) in zip(axes, shown.items(), strict=True):
    colors = [INK if is_champ else INK_2 for is_champ in comparison["is_champion"]]
    ax.barh(comparison["model_type"], comparison[column], height=0.55, color=colors)
    for y, value in enumerate(comparison[column]):
        ax.text(value + 0.01, y, f"{value:.3f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1.15)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    style_axes(ax)
fig.suptitle("Validation set · darkest bar = champion", x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Save the comparison to Gold
# MAGIC
# MAGIC The dashboard and the registration notebook (08) read this table, so the champion choice is recorded in
# MAGIC one place, with the MLflow run ID that links back to every detail.

# COMMAND ----------

metrics_rows = write_delta_table(
    spark.createDataFrame(comparison).withColumn("compared_at", F.current_timestamp()),
    METRICS_TABLE,
    comment="Latest validation and test metrics of each churn model, with the champion flagged. Built by notebook 07.",
)

# COMMAND ----------

# MAGIC %md
# MAGIC **Next:** `08_model_registration`. The cell below prints a short summary of this run.

# COMMAND ----------

print("=== 07_model_comparison summary ===")
for row in comparison.itertuples():
    print(
        f"{row.model_type:<20} threshold {row.decision_threshold:.2f} | val PR AUC {row.val_pr_auc:.3f} | "
        f"val recall {row.val_recall:.3f} | val precision {row.val_precision:.3f} | "
        f"val {F_NAME.upper()} {getattr(row, f'val_{F_NAME}'):.3f} | test {F_NAME.upper()} "
        f"{getattr(row, f'test_{F_NAME}'):.3f} | savings ${row.val_savings_vs_doing_nothing:,.0f}"
    )
print(f"champion            : {champion['model_type']} (run {champion['run_id']})")
print(f"written             : {METRICS_TABLE} ({metrics_rows} rows)")
