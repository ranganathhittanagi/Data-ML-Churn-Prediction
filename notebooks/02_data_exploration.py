# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Data Exploration (EDA)
# MAGIC
# MAGIC **Pipeline position:** Raw CSV → **Bronze (read only)** → Silver → Features → Model → Gold
# MAGIC
# MAGIC | | |
# MAGIC |---|---|
# MAGIC | **Reads** | `bronze.telco_customers_raw` |
# MAGIC | **Writes** | Nothing: exploration only |
# MAGIC | **Runs as** | On its own. It is not part of the jobs, because its output is decisions, not data |

# COMMAND ----------

# MAGIC %md
# MAGIC ### What, why and how
# MAGIC
# MAGIC | Question | Answer |
# MAGIC |---|---|
# MAGIC | **What are we doing?** | Profiling the raw data: its problems, the target (`Churn`), and how churn varies across customer groups and numbers. |
# MAGIC | **Why?** | A model can only learn patterns that already exist in the data. EDA tells us which patterns are there, what Silver must fix, and which metrics will be honest. |
# MAGIC | **How does it work?** | Spark `groupBy` / `agg` do all the heavy lifting. Only small summaries (a few dozen rows) come back to Python to draw charts, so this scales to millions of customers unchanged. |
# MAGIC | **Business problem** | It already names churn drivers the business can act on, before any model exists. |
# MAGIC | **Limitations** | Looking at one feature at a time hides interactions and confounding. For example, fiber customers also pay more: is it the price or the service? Correlation is not causation. This is exactly why we build models next. |
# MAGIC | **Why this over alternatives?** | Generic profilers (`dbutils.data.summarize`, ydata-profiling) describe every column. Targeted questions make every chart answer a modeling decision. We use the built-in profiler once, as a quick overview. |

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

from functools import reduce

import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# Chart colours (shared by every notebook): churn is always orange, "stayed" always blue, text in neutral inks.
from churn.evaluation.plots import CHURN_COLOR, GRID, INK, INK_2, STAYED_COLOR, SURFACE, style_axes
from churn.features.engineering import add_tenure_group
from churn.utils import get_logger, load_config

cfg = load_config()
log = get_logger("02_data_exploration", cfg.log_level)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · A typed view for exploration
# MAGIC
# MAGIC Bronze stores everything as text. To explore, we convert the numeric columns **temporarily**, inside this notebook only.
# MAGIC `try_cast` turns anything unparsable (like the blank `TotalCharges`) into null instead of failing, so we can count it.
# MAGIC The permanent, deliberate cleaning rules are decided at the end of this notebook and applied in notebook 03.
# MAGIC
# MAGIC We also add:
# MAGIC - **`churned`**, the target as a number: 1 if `Churn` = "Yes", else 0. Models need numbers, and the average of a 0/1 column is the churn rate.
# MAGIC - **`tenure_group`**, from the shared feature code, so this notebook and notebook 03 bucket tenure identically.
# MAGIC
# MAGIC `cache()` keeps this small table in memory, because we query it many times below.

# COMMAND ----------

bronze = spark.table(cfg.table("bronze_customers"))

eda = (
    bronze.drop("_corrupt_record", "_ingested_at", "_source_file")
    .withColumn("SeniorCitizen", F.expr("try_cast(SeniorCitizen AS INT)"))
    .withColumn("tenure", F.expr("try_cast(tenure AS INT)"))
    .withColumn("MonthlyCharges", F.expr("try_cast(MonthlyCharges AS DOUBLE)"))
    .withColumn("TotalCharges", F.expr("try_cast(TotalCharges AS DOUBLE)"))
    .withColumn("churned", (F.col("Churn") == "Yes").cast("int"))
)
eda = add_tenure_group(eda, cfg.section("features")["tenure_groups"]).cache()

TOTAL = eda.count()
display(eda.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Data health: missing values and duplicates
# MAGIC
# MAGIC **Why missing values matter in ML.** Most algorithms cannot accept an empty value. Spark's `VectorAssembler`, which
# MAGIC packs features into the vector a model reads, raises an error on nulls by default. There are three common fixes:
# MAGIC
# MAGIC | Fix | When it fits |
# MAGIC |---|---|
# MAGIC | Drop the rows | Few rows affected, and they are not special |
# MAGIC | Fill with the mean or median | The value really is unknown |
# MAGIC | Fill using domain knowledge | We know *why* it is missing |
# MAGIC
# MAGIC Start with Databricks' built-in profiler for a quick overview, then answer the specific questions.

# COMMAND ----------

dbutils.data.summarize(eda)

# COMMAND ----------

missing_counts = (
    eda.agg(
        *[
            F.sum(F.when(F.col(c).isNull() | (F.trim(F.col(c).cast("string")) == ""), 1).otherwise(0)).alias(
                c
            )
            for c in eda.columns
        ]
    )
    .first()
    .asDict()
)
missing_nonzero = {c: n for c, n in missing_counts.items() if n}

duplicate_ids = TOTAL - eda.select("customerID").distinct().count()
duplicate_rows = TOTAL - eda.dropDuplicates().count()

print(f"Columns with missing values: {missing_nonzero or 'none'}")
print(f"Duplicate customer IDs: {duplicate_ids}  |  fully duplicated rows: {duplicate_rows}")

# COMMAND ----------

# MAGIC %md
# MAGIC **Who are the customers with no `TotalCharges`?** If they share something, the gap has a reason, and the reason tells us the fix.

# COMMAND ----------

no_total = eda.filter(F.col("TotalCharges").isNull())
display(no_total.select("customerID", "tenure", "MonthlyCharges", "TotalCharges", "Contract", "Churn"))

blank_with_tenure = no_total.filter(F.col("tenure") > 0).count()
tenure_zero_with_total = eda.filter((F.col("tenure") == 0) & F.col("TotalCharges").isNotNull()).count()
print(f"Blank TotalCharges with tenure > 0: {blank_with_tenure}")
print(f"tenure = 0 but TotalCharges present: {tenure_zero_with_total}")

# COMMAND ----------

# MAGIC %md
# MAGIC Every blank `TotalCharges` belongs to a customer with `tenure` = 0, and every tenure-0 customer has a blank.
# MAGIC They joined this month and have **not been billed yet**, so their true total is **0**.
# MAGIC
# MAGIC Filling with the mean would invent about $2,300 of past spending for someone who just arrived. That's a made-up fact the
# MAGIC model would learn from. Domain knowledge wins: **fill with 0 in Silver**. None of them churned, which also fits: you
# MAGIC cannot leave before your first bill.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · The target and class imbalance
# MAGIC
# MAGIC **Concept: class imbalance.** When one outcome is much rarer than the other, the classes are *imbalanced*.
# MAGIC
# MAGIC Only about 1 in 4 customers churned. A "model" that always answers **"stays"** would be right about 73% of the time,
# MAGIC and would catch **zero** churners. So:
# MAGIC - **Accuracy alone is misleading.** We will judge models on **recall**, the share of real churners we catch, and
# MAGIC   **precision**, the share of flagged customers who really churn.
# MAGIC - **The train/test split must be stratified**, so every part keeps the same churn share.
# MAGIC - **Models get class weights**, so missing a churner costs more during training than a false alarm.

# COMMAND ----------

churners = eda.agg(F.sum("churned")).first()[0]
OVERALL_RATE = churners / TOTAL
baseline_accuracy = 1 - OVERALL_RATE

display(eda.groupBy("Churn").count().withColumn("share", F.round(F.col("count") / TOTAL, 3)))
print(f"Churn rate: {OVERALL_RATE:.1%}")
print(f"Accuracy of always predicting 'stays': {baseline_accuracy:.1%}  <- any real model must beat this")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Churn rate by customer segment
# MAGIC
# MAGIC **Concept: churn rate and lift.**
# MAGIC - **Churn rate** of a segment = churners in the segment ÷ customers in the segment.
# MAGIC - **Lift** = segment churn rate ÷ overall churn rate. A lift of **1.6** means "60% more likely to churn than an average
# MAGIC   customer". A lift of **0.1** means "a tenth as likely".
# MAGIC
# MAGIC Segments with lift far from 1 are where a model will find signal. One `groupBy` per feature gives a long table of every
# MAGIC segment. It is collected to pandas only because it is about 50 rows, small enough for a chart.

# COMMAND ----------

CATEGORICAL = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure_group",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def churn_profile(df: DataFrame, feature: str) -> DataFrame:
    """Customers, churners, churn rate and lift for each value of one feature."""
    return (
        df.groupBy(F.col(feature).cast("string").alias("segment"))
        .agg(F.count(F.lit(1)).alias("customers"), F.sum("churned").alias("churners"))
        .select(
            F.lit(feature).alias("feature"),
            "segment",
            "customers",
            F.round(F.col("customers") / TOTAL, 3).alias("share_of_customers"),
            "churners",
            F.round(F.col("churners") / F.col("customers"), 3).alias("churn_rate"),
            F.round(F.col("churners") / F.col("customers") / OVERALL_RATE, 2).alias("lift"),
        )
    )


profiles = reduce(DataFrame.unionByName, [churn_profile(eda, f) for f in CATEGORICAL])
profiles_pdf = profiles.toPandas()
display(profiles.orderBy(F.desc("lift")))

# COMMAND ----------

# MAGIC %md
# MAGIC The four segments that matter most for the business dashboard later, drawn as bars.
# MAGIC The dashed line is the overall churn rate. Bars to its right are above-average risk.

# COMMAND ----------

PANELS = ["Contract", "tenure_group", "PaymentMethod", "InternetService"]
NATURAL_ORDER = {"Contract", "tenure_group"}  # keep their real order instead of sorting by rate


def plot_churn_rate_panels(pdf: pd.DataFrame, features: list[str], overall_rate: float) -> None:
    sizes = [int((pdf["feature"] == f).sum()) for f in features]
    fig, axes = plt.subplots(
        len(features),
        1,
        figsize=(9, 0.45 * sum(sizes) + 1.1 * len(features)),
        gridspec_kw={"height_ratios": sizes},
        facecolor=SURFACE,
    )
    x_max = pdf[pdf["feature"].isin(features)]["churn_rate"].max() * 100 + 18
    for ax, feature in zip(axes, features, strict=True):
        part = pdf[pdf["feature"] == feature]
        part = part.sort_values(
            "segment" if feature in NATURAL_ORDER else "churn_rate", ascending=feature in NATURAL_ORDER
        )
        ax.barh(part["segment"], part["churn_rate"] * 100, height=0.55, color=CHURN_COLOR)
        ax.invert_yaxis()
        ax.axvline(overall_rate * 100, color=INK_2, linewidth=1, linestyle="--")
        for y, (rate, n) in enumerate(zip(part["churn_rate"], part["customers"], strict=True)):
            ax.text(
                rate * 100 + 0.8,
                y,
                f"{rate:.0%}  (n={n:,})",
                va="center",
                fontsize=9,
                color=INK,
                bbox={
                    "facecolor": SURFACE,
                    "edgecolor": "none",
                    "pad": 1,
                },  # keeps the dashed line off the text
            )
        ax.set_title(feature, loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.set_xlim(0, x_max)
        style_axes(ax)
    axes[-1].set_xlabel("Churn rate (%)", color=INK_2)
    fig.suptitle(
        f"Churn rate by segment  ·  dashed line = overall {overall_rate:.1%}",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=12,
    )
    fig.tight_layout()
    plt.show()


plot_churn_rate_panels(profiles_pdf, PANELS, OVERALL_RATE)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Numeric features: do churners look different?
# MAGIC
# MAGIC Three numbers describe each customer's account: `tenure` (months), `MonthlyCharges` and `TotalCharges` (dollars).
# MAGIC We compare their typical values and their shapes for churners and stayers.
# MAGIC
# MAGIC The histograms are built **in Spark**. Each value is rounded down to a bin, such as 0–6 or 6–12 months, and counted per
# MAGIC group. Only about 20 bins per feature return to Python. Each line shows the **share of its own group** in each bin, so
# MAGIC 1,869 churners and 5,174 stayers can be compared fairly.

# COMMAND ----------

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BIN_WIDTH = {"tenure": 6, "MonthlyCharges": 10, "TotalCharges": 500}

numeric_summary = eda.groupBy("Churn").agg(
    *[F.round(F.avg(c), 1).alias(f"{c}_mean") for c in NUMERIC],
    *[F.percentile_approx(c, 0.5).alias(f"{c}_median") for c in NUMERIC],
)
display(numeric_summary)


def binned_shares(df: DataFrame, column: str, width: float) -> pd.DataFrame:
    """Share of each group (stayed / churned) per bin, computed in Spark."""
    counts = (
        df.filter(F.col(column).isNotNull())
        .withColumn("bin", F.floor(F.col(column) / width) * width)
        .groupBy("bin")
        .pivot("churned", [0, 1])
        .count()
        .toPandas()
        .set_index("bin")
        .rename(columns=int)  # pivot names its columns "0" and "1"; use the numbers 0 and 1
        .sort_index()
    )
    full_range = range(int(counts.index.min()), int(counts.index.max()) + int(width), int(width))
    counts = counts.reindex(full_range, fill_value=0).fillna(0)
    return counts / counts.sum() * 100


fig, axes = plt.subplots(1, 3, figsize=(15, 4), facecolor=SURFACE)
for i, (ax, column) in enumerate(zip(axes, NUMERIC, strict=True)):
    shares = binned_shares(eda, column, BIN_WIDTH[column])
    edges = list(shares.index) + [shares.index[-1] + BIN_WIDTH[column]]
    for group, label, color in [(0, "Stayed", STAYED_COLOR), (1, "Churned", CHURN_COLOR)]:
        ax.stairs(shares[group], edges, linewidth=2, color=color, label=label, baseline=None)
        if i == 0:  # name each line once, where it rises furthest above the other line
            spot = (shares[group] - shares[1 - group]).idxmax()
            ax.annotate(
                label,
                (spot + BIN_WIDTH[column] / 2, shares[group][spot]),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                color=INK,
                fontsize=9,
            )
    ax.set_title(column, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_ylabel("% of group" if i == 0 else "", color=INK_2)
    style_axes(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right", frameon=False, ncol=2, labelcolor=INK)
fig.suptitle("How churners and stayers are distributed", x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 · How the numeric features relate to each other
# MAGIC
# MAGIC **Concept: correlation.** Pearson correlation runs from -1 to +1. Near ±1 means two columns move together almost in
# MAGIC lockstep. Near 0 means no straight-line relationship. Correlation with the 0/1 `churned` column shows **direction**:
# MAGIC negative means "more of this, less churn".
# MAGIC
# MAGIC **Concept: multicollinearity.** `TotalCharges` is roughly `tenure × MonthlyCharges`, so it largely repeats information
# MAGIC we already have. Prediction does not suffer much. But in Logistic Regression, two near-duplicate columns can **split or
# MAGIC swap weight** between them, which makes individual coefficients harder to interpret. Regularization in notebook 04
# MAGIC dampens this, and we will see it in the coefficients. Tree models in notebooks 05 and 06 are not affected.

# COMMAND ----------

corr_pairs = [("tenure", "TotalCharges"), ("MonthlyCharges", "TotalCharges"), ("tenure", "MonthlyCharges")]
correlations = (
    eda.na.drop(subset=["TotalCharges"])
    .agg(
        *[F.round(F.corr(a, b), 3).alias(f"{a} ~ {b}") for a, b in corr_pairs],
        *[F.round(F.corr(c, "churned"), 3).alias(f"{c} ~ churned") for c in NUMERIC],
    )
    .first()
    .asDict()
)
for pair, value in correlations.items():
    print(f"{pair:<32} {value:+.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Observations
# MAGIC
# MAGIC Approximate values are for this dataset. Your output above shows the exact ones.
# MAGIC
# MAGIC 1. **Contract is the strongest single signal.** Month-to-month customers churn at about 43%, versus about 11% on one-year
# MAGIC    and about 3% on two-year contracts. Commitment keeps customers.
# MAGIC 2. **The first year is the danger zone.** Close to half of customers in their first 12 months churn. After 4 years, it is
# MAGIC    under 10%. Churners have a median tenure of about 10 months, against about 38 for stayers.
# MAGIC 3. **Electronic check payers churn at about 45%**, roughly 3 times the rate of automatic payers. Automatic payment is
# MAGIC    friction that keeps people.
# MAGIC 4. **Fiber optic customers churn at about 42%**, more than twice the rate of DSL customers, despite getting the premium
# MAGIC    service. They also pay the most. Price, service quality, or both? EDA cannot tell. A model weighs these together.
# MAGIC 5. **Higher monthly charges go with more churn.** Churners average about $74 a month, against about $61 for stayers.
# MAGIC 6. **Protective services matter.** Customers without online security or tech support churn at about 42%, versus about
# MAGIC    15% with them.
# MAGIC 7. **Demographics are mixed.** Senior citizens churn more, at about 42%. Customers without a partner or dependents churn
# MAGIC    more. **Gender shows almost no difference.**
# MAGIC 8. **Data health is good.** No duplicates. The only missing values are the 11 `TotalCharges` blanks explained above.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Decisions for Silver (notebook 03)
# MAGIC
# MAGIC | Finding | Decision | Why |
# MAGIC |---|---|---|
# MAGIC | 11 blank `TotalCharges`, all tenure 0 | Fill with 0 | Not billed yet. The true value is known, so do not invent one. |
# MAGIC | No duplicate IDs today | De-duplicate on `customerID` anyway | A cheap safeguard if a future file repeats a customer. |
# MAGIC | `Churn` is Yes/No text | Store as `churn` = 1/0 | Models need a numeric label. |
# MAGIC | "No internet service" / "No phone service" in 7 service columns | Replace with "No" | That fact is already in `InternetService` and `PhoneService`. Repeating it creates redundant, perfectly correlated columns. |
# MAGIC | Churn risk is not a straight line over tenure | Add `tenure_group` | Lets Logistic Regression give each stage of the customer's life its own weight. |
# MAGIC | Gender shows little effect | **Keep it** | One-feature-at-a-time views can miss interactions. Let the model and regularization decide. |
# MAGIC | `customerID` | Never a feature | It is an identifier. A model could memorize it, which is a form of leakage that fails on new customers. |
# MAGIC | About 26.5% churn | Stratified split, class weights, recall-focused metrics | See Step 3. |
# MAGIC | Mixed-case names like `MonthlyCharges` | snake_case in Silver | Consistent naming for SQL and code. |
# MAGIC
# MAGIC **Next:** `03_data_preparation` applies these decisions and writes the Silver tables.
# MAGIC
# MAGIC The cell below prints a short summary of this run.

# COMMAND ----------


def rates(feature: str) -> str:
    part = profiles_pdf[profiles_pdf["feature"] == feature]
    part = part.sort_values(
        "segment" if feature in NATURAL_ORDER else "churn_rate", ascending=feature in NATURAL_ORDER
    )
    return " | ".join(f"{s} {r:.1%}" for s, r in zip(part["segment"], part["churn_rate"], strict=True))


top_lift = profiles_pdf.sort_values("lift", ascending=False).head(5)
means = {r["Churn"]: r.asDict() for r in numeric_summary.collect()}

print("=== 02_data_exploration summary ===")
print(f"rows                       : {TOTAL}")
print(f"missing values             : {missing_nonzero or 'none'}")
print(f"blank TotalCharges, tenure>0: {blank_with_tenure}")
print(f"duplicate IDs / rows       : {duplicate_ids} / {duplicate_rows}")
print(f"churn rate                 : {OVERALL_RATE:.1%}")
print(f"'always stays' accuracy    : {baseline_accuracy:.1%}")
for feature in PANELS:
    print(f"churn by {feature:<18}: {rates(feature)}")
print(
    "top 5 segments by lift     : "
    + " | ".join(
        f"{f}={s} ({lift:.2f})"
        for f, s, lift in zip(top_lift["feature"], top_lift["segment"], top_lift["lift"], strict=True)
    )
)
for c in ["tenure", "MonthlyCharges"]:
    print(f"mean {c:<15} stayed/churned: {means['No'][c + '_mean']} / {means['Yes'][c + '_mean']}")
for pair, value in correlations.items():
    print(f"corr {pair:<28}: {value:+.3f}")

eda.unpersist()
