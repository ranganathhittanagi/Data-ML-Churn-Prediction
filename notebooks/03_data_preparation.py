# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Data Preparation → Silver
# MAGIC
# MAGIC **Pipeline position:** Raw CSV → Bronze → **Silver → Features (+ split)** → Model → Gold
# MAGIC
# MAGIC | | |
# MAGIC |---|---|
# MAGIC | **Reads** | `bronze.telco_customers_raw` |
# MAGIC | **Writes** | `silver.telco_customers`: clean, typed customers<br>`silver.telco_model_input`: model-ready features and a fixed train / validation / test split |
# MAGIC | **Runs as** | Task `prepare_silver` of the `churn-training` job, or on its own |
# MAGIC
# MAGIC Both tables are overwritten on every run, so it is safe to re-run.

# COMMAND ----------

# MAGIC %md
# MAGIC ### What, why and how
# MAGIC
# MAGIC | Question | Answer |
# MAGIC |---|---|
# MAGIC | **What are we doing?** | Applying the decisions from notebook 02: typing and cleaning Bronze into a customer table, then adding engineered features and a stratified train / validation / test split for the models. |
# MAGIC | **Why?** | Models need numbers, no gaps, a numeric label and an honest held-out set. Preparing data once, in one place, means all three models train and test on identical rows, so comparing them is fair. |
# MAGIC | **How does it work?** | Spark column expressions only: `try_cast` for types, rule-based fills, de-duplication, row-level features, then a window function that cuts each class 70 / 15 / 15. |
# MAGIC | **Business problem** | A model is only as good as its preparation. A leaky split produces a model that scores brilliantly in testing and then fails on real customers, and the business finds out only after acting on it. |
# MAGIC | **Limitations** | The dataset is one snapshot. For churners, `tenure` and `total_charges` stopped growing the day they left. A production system builds features **as of a date before the outcome** (point-in-time correctness). We cannot do that with this data, so we note it. |
# MAGIC | **Why this over alternatives?** | One-hot encoding and scaling are **not** done here, because they learn from the data. They happen inside each model's pipeline, fit on training rows only (Step 5 explains why). Spark's `randomSplit` is neither stratified nor stable across clusters, so we assign the split ourselves (Step 6). |
# MAGIC
# MAGIC **Why two Silver tables?** `telco_customers` is the clean business record: the dashboard and SQL users read it, and any future model can start from it.
# MAGIC `telco_model_input` is *this model's view* of those customers. Modeling choices, such as merging categories or bucketing tenure, stay there and never distort the business table.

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

# MAGIC %load_ext autoreload
# MAGIC %autoreload 2

# COMMAND ----------

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from churn.features.engineering import add_tenure_group
from churn.features.split import assign_split, split_summary
from churn.utils import get_logger, load_config
from churn.utils.delta import table_version, write_delta_table

cfg = load_config()
log = get_logger("03_data_preparation", cfg.log_level)

BRONZE_TABLE = cfg.table("bronze_customers")
SILVER_TABLE = cfg.table("silver_customers")
MODEL_INPUT_TABLE = cfg.table("silver_model_input")

FEATURES = cfg.section("features")
ID_COL, LABEL_COL = FEATURES["id_column"], FEATURES["label_column"]
CATEGORICAL, NUMERIC = FEATURES["categorical"], FEATURES["numeric"]
SPLIT = cfg.section("split")

log.info("Reading %s, writing %s and %s", BRONZE_TABLE, SILVER_TABLE, MODEL_INPUT_TABLE)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Read Bronze and set aside malformed lines
# MAGIC
# MAGIC Bronze keeps every line, even broken ones, as an audit record. A line that could not be split into 21 columns has no
# MAGIC trustworthy values, so Silver leaves it out and we report how many. Bronze itself is never changed.

# COMMAND ----------

bronze = spark.table(BRONZE_TABLE)
well_formed = bronze.filter(F.col("_corrupt_record").isNull())

bronze_rows = bronze.count()
malformed_rows = bronze_rows - well_formed.count()
print(f"Bronze rows: {bronze_rows:,}  |  malformed lines left out: {malformed_rows}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · The Silver contract: names, types and cleaning rules
# MAGIC
# MAGIC **Concept: Silver is the cleaned, conformed layer.** Bronze recorded what the source *said*. Silver records what it
# MAGIC *means*: proper types, one naming style, and explicit rules for every bad value. Each rule below comes from notebook 02.
# MAGIC
# MAGIC | Rule | Columns | Why |
# MAGIC |---|---|---|
# MAGIC | Trim spaces; an empty value becomes null | All text | `" "` is not a category. A null is honest, and the checks in Step 4 stop the run on any null we did not plan for. |
# MAGIC | `try_cast` to INT or DOUBLE | `senior_citizen`, `tenure`, `monthly_charges`, `total_charges` | Unparsable text becomes null instead of crashing mid-job, so the checks can report it clearly. |
# MAGIC | Blank `total_charges` with `tenure` = 0 becomes **0.0** | `total_charges` | Not billed yet, so the true value is 0. Only for tenure 0: a blank with tenure > 0 would be a real error, so it stays null and stops the run. |
# MAGIC | "Yes" / "No" becomes **1 / 0** | `churn` | Models need a numeric label. Any other value becomes null and stops the run. |
# MAGIC | snake_case names | All | One naming style for SQL and code. |
# MAGIC
# MAGIC One line per column makes this cell the Silver contract: every name, type and rule is visible in one place.

# COMMAND ----------


def clean_text(column: str) -> Column:
    """Trim spaces; an empty value becomes null instead of passing as a real category."""
    return F.nullif(F.trim(F.col(column)), F.lit(""))


tenure = clean_text("tenure").try_cast("int")
total_charges = clean_text("TotalCharges").try_cast("double")
churn_text = clean_text("Churn")

typed = well_formed.select(
    clean_text("customerID").alias("customer_id"),
    clean_text("gender").alias("gender"),
    clean_text("SeniorCitizen").try_cast("int").alias("senior_citizen"),
    clean_text("Partner").alias("partner"),
    clean_text("Dependents").alias("dependents"),
    tenure.alias("tenure"),
    clean_text("PhoneService").alias("phone_service"),
    clean_text("MultipleLines").alias("multiple_lines"),
    clean_text("InternetService").alias("internet_service"),
    clean_text("OnlineSecurity").alias("online_security"),
    clean_text("OnlineBackup").alias("online_backup"),
    clean_text("DeviceProtection").alias("device_protection"),
    clean_text("TechSupport").alias("tech_support"),
    clean_text("StreamingTV").alias("streaming_tv"),
    clean_text("StreamingMovies").alias("streaming_movies"),
    clean_text("Contract").alias("contract"),
    clean_text("PaperlessBilling").alias("paperless_billing"),
    clean_text("PaymentMethod").alias("payment_method"),
    clean_text("MonthlyCharges").try_cast("double").alias("monthly_charges"),
    F.when(total_charges.isNull() & (tenure == 0), F.lit(0.0))
    .otherwise(total_charges)
    .alias("total_charges"),
    F.when(churn_text == "Yes", 1).when(churn_text == "No", 0).cast("int").alias("churn"),
    F.col("_ingested_at"),
)

filled_total_charges = well_formed.filter(total_charges.isNull() & (tenure == 0)).count()
print(f"total_charges filled with 0 (tenure 0, not billed yet): {filled_total_charges}")
typed.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · One row per customer
# MAGIC
# MAGIC There are no duplicate IDs today. The de-duplication is a cheap safeguard in case a future file repeats a customer.
# MAGIC A customer counted twice would get double weight in training, and could land in both the training and the test set,
# MAGIC so the model would be tested on someone it already memorized.
# MAGIC
# MAGIC `dropDuplicates` keeps one arbitrary row per ID. If real duplicates ever appear with different values, deciding which
# MAGIC row is correct (the latest? the most complete?) is a business rule. The summary cell reports how many duplicates were dropped, so the choice is never silent.

# COMMAND ----------

typed_rows = typed.count()
silver = typed.dropDuplicates([ID_COL]).withColumn("_processed_at", F.current_timestamp())
duplicates_dropped = typed_rows - silver.count()
print(f"Duplicate customers dropped: {duplicates_dropped}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Check, then write `silver.telco_customers`
# MAGIC
# MAGIC **Concept: fail before writing, not after.** A null that reaches training makes Spark's `VectorAssembler` raise an error
# MAGIC in notebook 04, far from its cause. Worse, a duplicate silently skews the model. So we check here, where the cause is
# MAGIC obvious, and refuse to write a table that would break the next step.
# MAGIC
# MAGIC These are guard rails. Notebook 10 adds checks focused on what the models need, with a results table.

# COMMAND ----------


def check_before_write(df: DataFrame, table: str) -> None:
    """Stop the run if any column has a null or any customer appears twice. One Spark job for all checks."""
    stats = (
        df.agg(
            F.count(F.lit(1)).alias("__rows"),
            F.countDistinct(ID_COL).alias("__ids"),
            *[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns],
        )
        .first()
        .asDict()
    )
    rows, ids = stats.pop("__rows"), stats.pop("__ids")
    problems = [f"{column} has {n} nulls" for column, n in stats.items() if n]
    if ids != rows:
        problems.append(f"{rows - ids} customers appear more than once")
    if problems:
        raise ValueError(f"Not writing {table}: " + "; ".join(problems))
    print(f"Checks passed for {table}: {rows:,} rows, no nulls, one row per customer")


check_before_write(silver, SILVER_TABLE)
silver_rows = write_delta_table(
    silver,
    SILVER_TABLE,
    comment="IBM Telco customers: typed, cleaned and de-duplicated. churn is 1 = left, 0 = stayed.",
)
display(spark.table(SILVER_TABLE).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Feature engineering
# MAGIC
# MAGIC **Concept: a feature** is one input column the model learns from. **Feature engineering** reshapes raw columns so a
# MAGIC pattern becomes easier for the model to see.
# MAGIC
# MAGIC **Concept: data leakage** means the model sees information during training that it will not have when predicting for
# MAGIC real. Its test scores look great, and then it disappoints in production. Three kinds matter here:
# MAGIC
# MAGIC | Kind | Example | How we avoid it |
# MAGIC |---|---|---|
# MAGIC | **Target leakage** | A feature recorded *because* the customer left, such as a cancellation date | No such columns exist here. The snapshot limitation is in the table at the top |
# MAGIC | **Train / test contamination** | Learning anything from test rows, such as a mean used for scaling | Only row-level features here. Anything learned from data is fit on training rows in notebook 04 |
# MAGIC | **Identifier leakage** | `customer_id` as a feature lets a model memorize individuals | The ID is kept for joining results, never as an input |
# MAGIC
# MAGIC **Which transformations are safe before the split?** Only those that look at one row at a time:
# MAGIC
# MAGIC | Transformation | Learns from other rows? | Where |
# MAGIC |---|---|---|
# MAGIC | Merge "No internet service" / "No phone service" into "No" | No | Here |
# MAGIC | `tenure_group` (edges fixed in config) | No | Here |
# MAGIC | `num_addon_services` (a count within the row) | No | Here |
# MAGIC | One-hot encoding (learns the list of categories) | **Yes** | Notebook 04, on training rows |
# MAGIC | Scaling (learns each column's mean and spread) | **Yes** | Notebook 04, on training rows |
# MAGIC
# MAGIC An honest caveat: we chose the tenure edges after looking at all the data in notebook 02, test rows included. The risk is
# MAGIC small because they are round business boundaries (1, 2 and 4 years), not values tuned to fit the data.

# COMMAND ----------

# MAGIC %md
# MAGIC **The three features we add or change:**
# MAGIC
# MAGIC 1. **Merge redundant categories.** "No internet service" in six add-on columns repeats what `internet_service` = "No"
# MAGIC    already says, and "No phone service" does the same in `multiple_lines`. After one-hot encoding, those repeats become
# MAGIC    perfectly correlated columns. For Logistic Regression that is the multicollinearity problem from notebook 02.
# MAGIC 2. **`tenure_group`.** Churn risk falls steeply in the first year, then flattens. One straight line over `tenure` cannot
# MAGIC    bend, so the groups let Logistic Regression give each life stage its own weight. We keep `tenure` too: the line gives
# MAGIC    the overall trend and the groups correct it.
# MAGIC 3. **`num_addon_services`**: how many of the six internet add-ons a customer has. Each add-on is another reason to stay
# MAGIC    (switching cost). One count is easier to learn from than six separate yes/no columns.

# COMMAND ----------

INTERNET_ADDONS = [
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]

engineered = (
    spark.table(SILVER_TABLE)
    .replace({"No internet service": "No"}, subset=INTERNET_ADDONS)
    .replace({"No phone service": "No"}, subset=["multiple_lines"])
    .withColumn("num_addon_services", sum((F.col(c) == "Yes").cast("int") for c in INTERNET_ADDONS))
)
engineered = add_tenure_group(engineered, FEATURES["tenure_groups"])

# COMMAND ----------

# MAGIC %md
# MAGIC **Does the new count carry signal?** Always check an engineered feature before trusting it. Among customers who have
# MAGIC internet, churn should fall as the number of add-ons rises.
# MAGIC
# MAGIC Customers *without* internet also have 0 add-ons, yet they rarely churn. So the count only makes sense **together with**
# MAGIC `internet_service`. That is an *interaction*. Logistic Regression adds effects up and cannot combine them on its own.
# MAGIC Trees, in notebooks 05 and 06, learn such combinations directly. This is one reason tree models often beat linear ones.

# COMMAND ----------

addon_profile = (
    engineered.withColumn("has_internet", F.col("internet_service") != "No")
    .groupBy("has_internet", "num_addon_services")
    .agg(F.count(F.lit(1)).alias("customers"), F.round(F.avg(LABEL_COL), 3).alias("churn_rate"))
    .orderBy(F.desc("has_internet"), "num_addon_services")
)
display(addon_profile)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 · A stratified train / validation / test split
# MAGIC
# MAGIC **Concept: three sets, three jobs.**
# MAGIC
# MAGIC | Set | Share | Used for | Analogy |
# MAGIC |---|---|---|---|
# MAGIC | **train** | 70% | Fitting the model, including cross-validation to tune its settings (notebook 04) | Homework |
# MAGIC | **validation** | 15% | Choosing the decision threshold and the champion model | Practice exam |
# MAGIC | **test** | 15% | One final, honest score, looked at once at the end | The real exam |
# MAGIC
# MAGIC Why not just train and test? If we choose the threshold and the best model by looking at test scores, our choices fit
# MAGIC the test set, and the score we report is optimistic. The validation set absorbs those choices, so test stays unseen.
# MAGIC
# MAGIC **Concept: stratification.** Each set keeps the overall 26.5% churn rate. A purely random 15% sample of about 1,050
# MAGIC customers could land anywhere from roughly 24% to 29% churn by chance. For a minority class, that wobble moves every metric.
# MAGIC
# MAGIC **How** (`churn.features.split.assign_split`): churners and stayers are handled separately. Each group is shuffled by a
# MAGIC hash of the customer ID mixed with the seed, and cut at 70% and 85%. Hashing the ID, instead of using `rand()`, gives the
# MAGIC same split on any cluster, however Spark partitions the data.
# MAGIC
# MAGIC **Why store the split as a column?** All three models then see identical rows, so their scores can be compared, and
# MAGIC anyone can query exactly which customers were held out.

# COMMAND ----------

model_input = assign_split(
    engineered,
    label_col=LABEL_COL,
    id_col=ID_COL,
    fractions=SPLIT["fractions"],
    seed=cfg.seed,
    split_col=SPLIT["column"],
).select(ID_COL, *CATEGORICAL, *NUMERIC, LABEL_COL, SPLIT["column"])

print(f"Model input columns: 1 id + {len(CATEGORICAL)} categorical + {len(NUMERIC)} numeric + label + split")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7 · Check, then write `silver.telco_model_input`

# COMMAND ----------

check_before_write(model_input, MODEL_INPUT_TABLE)
model_input_rows = write_delta_table(
    model_input,
    MODEL_INPUT_TABLE,
    comment=(
        "Model-ready Telco churn features: row-level engineered features, label churn (1/0) and a fixed, "
        "stratified train/validation/test split. Built from silver.telco_customers."
    ),
)
splits = split_summary(spark.table(MODEL_INPUT_TABLE), LABEL_COL, SPLIT["column"])
display(splits)

# COMMAND ----------

# MAGIC %md
# MAGIC ## What we built
# MAGIC
# MAGIC | Table | Rows | Contents |
# MAGIC |---|---|---|
# MAGIC | `silver.telco_customers` | One per customer | Clean business record: 21 typed, snake_case columns plus `_ingested_at` and `_processed_at` |
# MAGIC | `silver.telco_model_input` | One per customer | `customer_id`, 16 categorical and 5 numeric features, the `churn` label and the `split` |
# MAGIC
# MAGIC The feature lists live in `config/config.yaml` under `features`, so notebooks 04–06 and 09 read the same list.
# MAGIC
# MAGIC **Next:** `04_logistic_regression` builds the encoding pipeline on the training rows and trains the first model.
# MAGIC
# MAGIC The cell below prints a short summary of this run.

# COMMAND ----------

addon_rates = {
    r["num_addon_services"]: r["churn_rate"] for r in addon_profile.filter("has_internet").collect()
}

print("=== 03_data_preparation summary ===")
print(f"bronze rows                 : {bronze_rows}")
print(f"malformed lines left out    : {malformed_rows}")
print(f"duplicate customers dropped : {duplicates_dropped}")
print(f"total_charges filled with 0 : {filled_total_charges}")
print(
    f"{SILVER_TABLE}: {silver_rows} rows, {len(spark.table(SILVER_TABLE).columns)} columns, "
    f"version {table_version(spark, SILVER_TABLE)}"
)
print(
    f"{MODEL_INPUT_TABLE}: {model_input_rows} rows, {len(spark.table(MODEL_INPUT_TABLE).columns)} columns, "
    f"version {table_version(spark, MODEL_INPUT_TABLE)}"
)
print(f"features                    : {len(CATEGORICAL)} categorical + {len(NUMERIC)} numeric")
for row in splits.collect():
    print(
        f"split {row[SPLIT['column']]:<22}: {row['rows']:>5} rows ({row['share']:.0%}), "
        f"churn rate {row['churn_rate']:.1%}"
    )
print(
    "churn by add-ons (internet) : "
    + " | ".join(f"{n}: {rate:.0%}" for n, rate in sorted(addon_rates.items()))
)
