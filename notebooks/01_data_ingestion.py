# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Data Ingestion → Bronze
# MAGIC
# MAGIC **Pipeline position:** **Raw CSV → Bronze** → Silver → Features → Model → Gold
# MAGIC
# MAGIC | | |
# MAGIC |---|---|
# MAGIC | **Reads** | The IBM Telco CSV, downloaded into a Unity Catalog Volume if it is not there yet |
# MAGIC | **Writes** | `bronze.telco_customers_raw` |
# MAGIC | **Runs as** | Task `ingest_bronze` of the `churn-training` job, or on its own |
# MAGIC
# MAGIC Safe to re-run: it skips the download if the file is already there and overwrites the Bronze table.

# COMMAND ----------

# MAGIC %md
# MAGIC ### What, why and how
# MAGIC
# MAGIC | Question | Answer |
# MAGIC |---|---|
# MAGIC | **What are we doing?** | Landing the IBM Telco CSV in a Unity Catalog Volume and loading it, unchanged, into the Delta table `bronze.telco_customers_raw`. |
# MAGIC | **Why?** | Every later step, including model training, must be reproducible from an exact copy of the source. Bronze is that copy, plus two lineage columns: when each row was loaded and from which file. |
# MAGIC | **How does it work?** | Download the file → check its header against our expected columns → read every column as text → write to Delta. |
# MAGIC | **Business problem** | A churn model is only as trustworthy as its training data. If a column shifts or a label is wrong, the model quietly learns the wrong thing. Keeping an untouched copy lets us trace any prediction back to the source. |
# MAGIC | **Limitations** | A full-refresh batch load of one static file. It does not track changes between loads. The safeguards here are the header check and `_corrupt_record`; notebook 10 checks the data the models use. |
# MAGIC | **Why this over alternatives?** | *Auto Loader* is built for files that keep arriving; we have one file, so a plain batch read is simpler and cheaper. |

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup
# MAGIC Make the project's `src/` folder importable. The bundle deploys it next to this `notebooks/` folder,
# MAGIC and Databricks starts each notebook with the working directory set to the notebook's own folder.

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

from pyspark.sql import functions as F

from churn.data.ingestion import add_ingestion_metadata, ensure_source_file, read_header, read_raw_csv
from churn.data.schema import RAW_COLUMNS, validate_header
from churn.utils import get_logger, load_config
from churn.utils.delta import table_version, write_delta_table

cfg = load_config()
log = get_logger("01_data_ingestion", cfg.log_level)

BRONZE_TABLE = cfg.table("bronze_customers")
log.info("Target table: %s", BRONZE_TABLE)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Land the raw file in a Volume
# MAGIC
# MAGIC A **Unity Catalog Volume** is governed file storage: the same permissions and lineage as tables, but for files.
# MAGIC Keeping the original CSV means we can always rebuild Bronze and audit exactly what the model was trained on.
# MAGIC The download is skipped when the file is already there.

# COMMAND ----------

source_path = ensure_source_file(cfg)
display(dbutils.fs.ls(cfg.source_dir))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Check the header
# MAGIC
# MAGIC With an explicit schema, Spark maps CSV columns by **position**, not by name. If the publisher ever swapped two
# MAGIC columns, `MonthlyCharges` values would land in `tenure` with no error. Comparing header names first makes that loud.

# COMMAND ----------

validate_header(read_header(source_path))
log.info("Header matches the expected %d columns", len(RAW_COLUMNS))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Read with an explicit, all-text schema
# MAGIC
# MAGIC - **Why not `inferSchema`?** Inference guesses types by scanning the file. A blank in `TotalCharges` would make it a
# MAGIC   string in one load and a number in another. An explicit schema makes every load identical.
# MAGIC - **Why all text?** Bronze records what the source *said*. The 11 blank `TotalCharges` values stay visible as `" "`
# MAGIC   instead of silently becoming nulls. Silver will convert types on purpose.
# MAGIC - **`_corrupt_record`** captures any line that cannot be split into 21 columns, instead of crashing or dropping it.
# MAGIC   It is empty for good rows. Notebook 03 counts these lines and leaves them out of Silver.

# COMMAND ----------

raw_df = read_raw_csv(spark, source_path)
display(raw_df.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Write the Bronze Delta table
# MAGIC
# MAGIC - **Lineage columns:** `_ingested_at` (when) and `_source_file` (from where).
# MAGIC - **Overwrite** makes the load idempotent: running it twice gives the same table, not double the rows.
# MAGIC - **Delta** keeps every previous version, so an accidental bad load can be inspected or rolled back with time travel.

# COMMAND ----------

write_delta_table(
    add_ingestion_metadata(raw_df),
    BRONZE_TABLE,
    comment="IBM Telco Customer Churn, raw as received (all columns as strings) plus ingestion metadata.",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC These numbers preview what Silver must handle:
# MAGIC - **Blank `TotalCharges`** need a deliberate fix before the column can become a number.
# MAGIC - **Churn counts** show the **class imbalance**: about 1 churner for every 3 who stay. Notebook 02 explores why that matters.
# MAGIC
# MAGIC **Next:** `02_data_exploration`.
# MAGIC
# MAGIC The cell below prints a short summary of this run.

# COMMAND ----------

bronze = spark.table(BRONZE_TABLE)
stats = bronze.agg(
    F.count(F.lit(1)).alias("rows"),
    F.countDistinct("customerID").alias("distinct_customers"),
    F.sum(F.when(F.col("Churn") == "Yes", 1).otherwise(0)).alias("churn_yes"),
    F.sum(F.when(F.col("Churn") == "No", 1).otherwise(0)).alias("churn_no"),
    F.sum(F.when(F.trim("TotalCharges") == "", 1).otherwise(0)).alias("blank_total_charges"),
    F.sum(F.when(F.col("_corrupt_record").isNotNull(), 1).otherwise(0)).alias("malformed_lines"),
).first()

print("=== 01_data_ingestion summary ===")
print(f"table               : {BRONZE_TABLE}")
print(f"columns             : {len(bronze.columns)}")
for name, value in stats.asDict().items():
    print(f"{name:<20}: {value}")
print(f"churn rate          : {stats['churn_yes'] / stats['rows']:.1%}")
print(f"latest version      : {table_version(spark, BRONZE_TABLE)}")
