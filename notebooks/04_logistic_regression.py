# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Logistic Regression: the baseline model
# MAGIC
# MAGIC **Pipeline position:** Raw CSV → Bronze → Silver → Features → **Model** → Gold
# MAGIC
# MAGIC | | |
# MAGIC |---|---|
# MAGIC | **Reads** | `silver.telco_model_input` |
# MAGIC | **Writes** | No tables: one MLflow run in the experiment `/Users/<you>/customer-churn-prediction` |
# MAGIC | **Runs as** | Task `train_logistic_regression` of the `churn-training` job, or on its own |
# MAGIC
# MAGIC Re-running creates a new MLflow run; nothing is overwritten. Cross-validation (Step 4) is the slow part: 27 small
# MAGIC model fits.

# COMMAND ----------

# MAGIC %md
# MAGIC ### What, why and how
# MAGIC
# MAGIC | Question | Answer |
# MAGIC |---|---|
# MAGIC | **What are we doing?** | Training a Logistic Regression churn model on the training rows, tuning it with cross-validation, choosing a decision threshold on the validation rows, scoring it once on the test rows, and recording everything in MLflow. |
# MAGIC | **Why?** | It is the **baseline**: fast, well understood and fully explainable. Every coefficient says how one feature moves the odds of churn. Random Forest and XGBoost must beat it clearly to justify being harder to explain. |
# MAGIC | **How does it work?** | It adds up the features, each multiplied by a learned weight, and squashes that sum into a probability between 0 and 1 with the *sigmoid* function. Training searches for the weights that make the probabilities match the real outcomes best, with a penalty that keeps the weights small. Step 3 walks through it. |
# MAGIC | **Business problem** | A ranked list of customers likely to leave, with reasons a retention team can act on and explain, such as "month-to-month contract, pays by electronic check, first year". |
# MAGIC | **Limitations** | Each feature's effect is a straight line on the log-odds scale and effects simply add up. It cannot learn interactions (add-ons only matter *with* internet) unless we engineer them. Correlated features share or swap weight, which blurs their individual coefficients. Class weights also inflate its probabilities: they rank customers well but are not true churn chances. |
# MAGIC | **Why this over alternatives?** | Start simple. If a model you can explain line by line is nearly as good as a complex one, it is often the better production choice. Without a baseline, "XGBoost scores 0.85" means nothing. |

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

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import StandardScalerModel
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql import functions as F

from churn.evaluation.metrics import best_threshold, evaluate, threshold_table
from churn.evaluation.plots import (
    plot_confusion_matrix,
    plot_curves,
    plot_feature_weights,
    plot_threshold_tradeoff,
)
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
    log_spark_model,
    metrics_for_mlflow,
    set_experiment,
)
from churn.utils import get_logger, load_config
from churn.utils.delta import table_version

cfg = load_config()
log = get_logger("04_logistic_regression", cfg.log_level)

MODEL_INPUT_TABLE = cfg.table("silver_model_input")
FEATURES = cfg.section("features")
ID_COL, LABEL_COL = FEATURES["id_column"], FEATURES["label_column"]
CATEGORICAL, NUMERIC = FEATURES["categorical"], FEATURES["numeric"]
SPLIT_COL = cfg.section("split")["column"]
TRAINING = cfg.section("training")
LR_CONFIG = cfg.section("models")["logistic_regression"]
BETA = float(TRAINING["threshold_beta"])

# Databricks can log every Spark ML fit automatically. Cross-validation would then create 27 extra runs,
# so we switch that off and log exactly what we choose in Step 9.
mlflow.autolog(disable=True)

# Serverless / standard compute need a Volume folder for temporary model files (harmless elsewhere).
configure_ml_temp_dir(cfg.spark_ml_tmp_dir)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Load the fixed split and weight the classes
# MAGIC
# MAGIC The split was assigned once in notebook 03, so this notebook and the next two use the very same customers.
# MAGIC **Test rows are set aside now and not touched until Step 8.**
# MAGIC
# MAGIC **Concept: class weights.** Only about 27% of training rows are churners. Left alone, a model can score well by
# MAGIC mostly predicting "stays". A weight per row changes what training cares about:
# MAGIC
# MAGIC `weight = rows ÷ (2 × rows in that class)` → churners ≈ **1.9**, stayers ≈ **0.7**
# MAGIC
# MAGIC Both classes now carry the same total weight, so a missed churner costs about 2.8 times as much as a false alarm
# MAGIC during training. The weights are computed from **training rows only**: anything learned from data must be.

# COMMAND ----------

model_input = spark.table(MODEL_INPUT_TABLE)
data_version = table_version(spark, MODEL_INPUT_TABLE)
frames = split_frames(model_input, SPLIT_COL)

weights = balanced_class_weights(frames[TRAIN], LABEL_COL)
train = add_class_weight(frames[TRAIN], LABEL_COL, weights).cache()  # read many times by cross-validation
validation = frames[VALIDATION].cache()
test = frames[TEST]  # untouched until Step 8

train_rows, train_churners = train.agg(F.count(F.lit(1)), F.sum(LABEL_COL)).first()
validation_rows, test_rows = validation.count(), test.count()
print(f"Data: {MODEL_INPUT_TABLE} version {data_version}")
print(f"Rows  train {train_rows:,} | validation {validation_rows:,} | test {test_rows:,}")
print(f"Train churn rate {train_churners / train_rows:.1%}")
print(f"Class weights  stayer {weights[0]:.3f} | churner {weights[1]:.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · From columns to a feature vector
# MAGIC
# MAGIC **Concept: a Spark ML Pipeline** is a list of stages run in order. Two kinds of stage:
# MAGIC - an **Estimator** *learns* from data when you call `fit()`, and returns a fitted model;
# MAGIC - a **Transformer** just changes data when you call `transform()`.
# MAGIC
# MAGIC Spark models read one column holding a **vector** of numbers per row. Our shared preprocessing
# MAGIC (`churn.features.preprocessing`) builds it in four stages:
# MAGIC
# MAGIC | Stage | What it learns | What it does |
# MAGIC |---|---|---|
# MAGIC | `StringIndexer` | The categories of each text column | `"Two year"` → `2` |
# MAGIC | `OneHotEncoder` | How many categories there are | `2` → `[0, 0, 1]`: one 0/1 column per category, so no category is "bigger" than another |
# MAGIC | `StandardScaler` (numeric only) | Each column's mean and standard deviation | `tenure` 60 → +1.1 (standard deviations above average) |
# MAGIC | `VectorAssembler` | Nothing | Packs all of it into one `features` vector |
# MAGIC
# MAGIC **Why scale for Logistic Regression?** The penalty in Step 3 treats every weight alike. Unscaled, `total_charges`
# MAGIC (in thousands) would need a tiny weight and `senior_citizen` (0 or 1) a big one, so the penalty would hit them unfairly.
# MAGIC Spark's LR can also standardize internally; we scale explicitly instead, so the coefficients we read in Step 7
# MAGIC are on exactly the scale the model was fit on.
# MAGIC
# MAGIC **Unseen categories.** `handleInvalid="keep"` gives a category never seen in training (say, a new payment method
# MAGIC next year) a reserved slot that becomes all zeros, instead of crashing the scoring job. A side effect: every real
# MAGIC category keeps its own column. Step 3 explains why that is fine.
# MAGIC
# MAGIC Below, the preprocessing is fit **on training rows only**, just to look at its output.

# COMMAND ----------

preprocessing = build_preprocessing(CATEGORICAL, NUMERIC, scale_numeric=True)
peek = Pipeline(stages=preprocessing).fit(train)
peek_names = feature_names(peek, CATEGORICAL, NUMERIC)

print(
    f"{len(CATEGORICAL)} text columns → {len(peek_names) - len(NUMERIC)} indicator columns, plus {len(NUMERIC)} numeric"
)
print(f"Feature vector length: {len(peek_names)}")
print("First 8 positions:", peek_names[:8])
display(peek.transform(train).select(ID_COL, "contract", "tenure", FEATURES_COL).limit(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · How Logistic Regression works
# MAGIC
# MAGIC **1. A weighted sum.** Each feature gets a weight (a *coefficient*), plus one constant (the *intercept*):
# MAGIC
# MAGIC `z = intercept + w₁·x₁ + w₂·x₂ + … + w₄₃·x₄₃`
# MAGIC
# MAGIC **2. The sigmoid turns the sum into a probability.** `p = 1 / (1 + e^(−z))` squashes any number into 0–1:
# MAGIC
# MAGIC | z | −4 | −2 | 0 | +2 | +4 |
# MAGIC |---|---|---|---|---|---|
# MAGIC | p (churn) | 0.02 | 0.12 | 0.50 | 0.88 | 0.98 |
# MAGIC
# MAGIC **3. The sum is the log-odds.** Turning the formula around gives `z = ln(p ÷ (1 − p))`. `p ÷ (1 − p)` is the
# MAGIC **odds**: p = 0.25 means odds of 1 to 3 (0.33). So each coefficient is the change in log-odds for one unit of its
# MAGIC feature, and **e^coefficient is an odds ratio**: the number the odds are multiplied by. A coefficient of +0.69 doubles
# MAGIC the odds (e^0.69 ≈ 2); −0.69 halves them. Step 7 reads the model this way.
# MAGIC
# MAGIC **4. Training minimizes log loss.** For each customer, log loss = −ln(probability given to what really happened).
# MAGIC Saying 0.9 for a churner costs 0.11; saying 0.1 costs 2.3. Confident mistakes are punished hardest. Spark starts with
# MAGIC all weights at zero and improves them step by step, following the gradient (the direction that lowers the loss fastest)
# MAGIC with an optimizer called L-BFGS. `maxIter` caps the number of steps.
# MAGIC
# MAGIC **5. Regularization keeps weights small.** **Overfitting** is learning the noise of the training rows: great on them,
# MAGIC worse on new customers. The penalty added to the loss is
# MAGIC `regParam × (α·Σ|w| + (1 − α)/2·Σw²)`:
# MAGIC
# MAGIC | `elasticNetParam` (α) | Name | Effect |
# MAGIC |---|---|---|
# MAGIC | 0 | L2, *ridge* | Shrinks all weights smoothly. Correlated features share the weight |
# MAGIC | 1 | L1, *lasso* | Pushes weak weights to exactly 0: built-in feature selection |
# MAGIC | between | *elastic net* | A mix of both |
# MAGIC
# MAGIC `regParam` sets the strength. Too low risks overfitting; too high underfits (everything shrinks toward "average").
# MAGIC
# MAGIC **Why no `regParam` = 0 in the grid?** Each text column keeps one indicator per category, so those indicators always
# MAGIC add up to 1: the same information as the intercept. Without a penalty there would be endlessly many equally good
# MAGIC answers. Even a small penalty picks the one with the smallest weights. It also means you read category coefficients
# MAGIC by **comparing categories within one feature** (Step 7).
# MAGIC
# MAGIC **Concept: parameters vs hyperparameters.** Coefficients are *parameters*: `fit()` learns them. `regParam` and
# MAGIC `elasticNetParam` are *hyperparameters*: we set them before training. Step 4 picks them.

# COMMAND ----------

lr = LogisticRegression(
    featuresCol=FEATURES_COL,
    labelCol=LABEL_COL,
    weightCol=WEIGHT_COL,
    maxIter=LR_CONFIG["max_iter"],
    standardization=False,  # numeric features are already scaled in the pipeline (Step 2)
)
pipeline = Pipeline(stages=[*preprocessing, lr])

grid = (
    ParamGridBuilder()
    .addGrid(lr.regParam, LR_CONFIG["grid"]["reg_param"])
    .addGrid(lr.elasticNetParam, LR_CONFIG["grid"]["elastic_net_param"])
    .build()
)
print(f"{len(grid)} hyperparameter settings to compare")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Tune the hyperparameters with cross-validation
# MAGIC
# MAGIC **Concept: k-fold cross-validation.** The training rows are cut into 3 *folds*. Each setting is trained on 2 folds
# MAGIC and scored on the third, three times over, so every training row is scored once. The average of the 3 scores is the
# MAGIC setting's grade, and the spread shows how stable it is. 9 settings × 3 folds = **27 fits**. The winner is then refit on
# MAGIC all training rows. Validation and test rows play no part.
# MAGIC
# MAGIC The **whole pipeline** is refit inside each fold, encoders and scaler included, so a fold's held-out rows never shape
# MAGIC the preprocessing. That is the leakage rule from notebook 03, applied inside training.
# MAGIC
# MAGIC **Concept: why score on the area under the precision-recall curve (PR AUC)?** Both curves sweep every threshold:
# MAGIC
# MAGIC | Metric | Asks | Random guess scores | Under imbalance |
# MAGIC |---|---|---|---|
# MAGIC | ROC AUC | Is a random churner ranked above a random stayer? | 0.50 | Can flatter: thousands of stayers make many false alarms look like a small *rate* |
# MAGIC | **PR AUC** | Of the customers we flag, how many really churn, at each level of recall? | the churn rate, about 0.27 | Honest: every false alarm lowers precision directly |
# MAGIC
# MAGIC Precision is what the retention team feels: wasted offers. So PR AUC is the grade we tune on.

# COMMAND ----------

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
lr_model = best_model.stages[-1]
best_params = {"reg_param": lr_model.getRegParam(), "elastic_net_param": lr_model.getElasticNetParam()}

print(f"Best: regParam={best_params['reg_param']}, elasticNetParam={best_params['elastic_net_param']}")
print(f"CV PR AUC {results.loc[0, 'cv_mean']:.4f} ± {results.loc[0, 'cv_std']:.4f}")
display(results.round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC Read the table: if the top few settings are within about one standard deviation (`cv_std`) of each other, they are
# MAGIC effectively tied, and the data cannot tell them apart. Large `regParam` with `elasticNetParam` = 1 usually ranks last:
# MAGIC strong L1 zeroes out useful features.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Choose the decision threshold on the validation set
# MAGIC
# MAGIC **Concept: a probability is not a decision.** The model says "P(churn) = 0.42". The business must decide: offer a
# MAGIC discount or not? We flag a customer when P(churn) ≥ a **threshold**:
# MAGIC - a **lower** threshold flags more customers: higher **recall** (more churners caught), lower **precision** (more wasted offers);
# MAGIC - a **higher** threshold does the opposite.
# MAGIC
# MAGIC The common default of 0.5 has no business meaning. Class weights have also pushed this model's probabilities up,
# MAGIC because it trained as if churn were as common as staying.
# MAGIC
# MAGIC **Concept: the F2 score.** `F_β = (1 + β²)·P·R ÷ (β²·P + R)`. F1 (β = 1) weighs precision and recall equally. **F2**
# MAGIC treats recall as twice as important: losing a customer costs far more than a discount offered to someone who would
# MAGIC have stayed. We pick the threshold with the best F2.
# MAGIC
# MAGIC **Why on validation, not test?** Choosing the threshold is a form of fitting. Choosing it on the test rows would make
# MAGIC the test score optimistic. Spark counts churners and stayers in 100 probability bins; every threshold's metrics are
# MAGIC computed from those 100 rows (`churn.evaluation.metrics`).

# COMMAND ----------

val_scored = add_churn_probability(best_model.transform(validation)).cache()
val_thresholds = threshold_table(val_scored, LABEL_COL, PROBABILITY_COL, beta=BETA)
THRESHOLD = best_threshold(val_thresholds)
print(f"Threshold with the best F{BETA:g} on validation: {THRESHOLD:.2f}")

fig_threshold = plot_threshold_tradeoff(val_thresholds, THRESHOLD, BETA)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 · How good is it? Validation results
# MAGIC
# MAGIC **Concept: the confusion matrix** counts the four possible outcomes of a decision:
# MAGIC
# MAGIC | | Predicted: stays | Predicted: churns |
# MAGIC |---|---|---|
# MAGIC | **Actually stayed** | True negative (TN) | False positive (FP): a wasted offer |
# MAGIC | **Actually churned** | False negative (FN): a missed churner | True positive (TP): a churner caught |
# MAGIC
# MAGIC **Precision** = TP ÷ (TP + FP). **Recall** = TP ÷ (TP + FN). **Accuracy** = (TP + TN) ÷ all, which notebook 02 showed
# MAGIC can reach 73% by never flagging anyone. The table compares the default 0.5 with our tuned threshold.

# COMMAND ----------

val_at_default = evaluate(val_scored, LABEL_COL, PROBABILITY_COL, 0.5, BETA)
val_metrics = evaluate(val_scored, LABEL_COL, PROBABILITY_COL, THRESHOLD, BETA)
val_base_rate = (val_metrics["tp"] + val_metrics["fn"]) / validation_rows

shown = ["precision", "recall", "f_beta", "accuracy", "tp", "fp", "fn", "tn"]
comparison = pd.DataFrame({"threshold 0.50": val_at_default, f"threshold {THRESHOLD:.2f}": val_metrics}).T[
    shown
]
display(comparison.rename(columns={"f_beta": f"f{BETA:g}"}).round(3).reset_index(names="validation"))

fig_cm_validation = plot_confusion_matrix(val_metrics, f"Validation set · threshold {THRESHOLD:.2f}")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The two curves summarize ranking quality across **every** threshold, so they do not depend on our choice.
# MAGIC The dot marks where our threshold sits. The dashed lines are what random guessing would score.

# COMMAND ----------

fig_curves = plot_curves(
    val_thresholds, THRESHOLD, val_metrics["roc_auc"], val_metrics["pr_auc"], val_base_rate
)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7 · Reading the model: coefficients and odds ratios
# MAGIC
# MAGIC This is Logistic Regression's superpower. Positive coefficients raise the churn odds, negative ones lower them.
# MAGIC
# MAGIC - **Numeric features** were scaled, so a coefficient is the effect of **one standard deviation** more. The table
# MAGIC   below translates that back to real units, for example "about 25 more months of tenure multiplies the odds by …".
# MAGIC - **Category indicators** are read by comparing categories of the same feature. The odds ratio between two
# MAGIC   categories is `e^(coefficient A − coefficient B)`.
# MAGIC - **Correlated features**, like `tenure` and `total_charges`, show each one's effect *with the other held fixed*.
# MAGIC   That can make a sign look surprising. It is the multicollinearity effect from notebook 02, not a bug.
# MAGIC - A coefficient of exactly 0 was removed by the L1 penalty, if the winning setting used one.

# COMMAND ----------

names = feature_names(best_model, CATEGORICAL, NUMERIC)
assert len(names) == lr_model.numFeatures, "feature names do not line up with the model's coefficients"

coefficients = pd.DataFrame({"feature": names, "coefficient": lr_model.coefficients.toArray()})
coefficients["odds_ratio"] = np.exp(coefficients["coefficient"])
zeroed = int((coefficients["coefficient"] == 0).sum())
print(f"Intercept {lr_model.intercept:+.3f} | coefficients set to exactly 0 by L1: {zeroed} of {len(names)}")

fig_coefficients = plot_feature_weights(
    coefficients["feature"],
    coefficients["coefficient"],
    "Logistic Regression: 20 largest coefficients (log-odds)",
)
plt.show()

# COMMAND ----------

scaler = next(s for s in best_model.stages if isinstance(s, StandardScalerModel))
by_feature = coefficients.set_index("feature")["coefficient"]
numeric_effects = pd.DataFrame(
    {
        "feature": NUMERIC,
        "one_std_dev_in_real_units": scaler.std.toArray(),
        "coefficient": by_feature[NUMERIC].to_numpy(),
    }
)
numeric_effects["odds_ratio_per_std_dev"] = np.exp(numeric_effects["coefficient"])
display(numeric_effects.round(3))


def odds_ratio_between(feature: str, a: str, b: str) -> float:
    """How many times higher the churn odds are for category a than for category b, all else equal."""
    return float(np.exp(by_feature[f"{feature}={a}"] - by_feature[f"{feature}={b}"]))


contrasts = {
    "contract: Month-to-month vs Two year": odds_ratio_between("contract", "Month-to-month", "Two year"),
    "payment: Electronic check vs Credit card": odds_ratio_between(
        "payment_method", "Electronic check", "Credit card (automatic)"
    ),
    "internet: Fiber optic vs DSL": odds_ratio_between("internet_service", "Fiber optic", "DSL"),
    "tech_support: No vs Yes": odds_ratio_between("tech_support", "No", "Yes"),
}
for label, ratio in contrasts.items():
    print(f"{label:<42} odds ratio {ratio:5.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC Compare with notebook 02. Contract, payment method, fiber and tenure were the strongest single-feature signals there.
# MAGIC The model confirms them, and now each effect is measured **with all the others held fixed**. For example,
# MAGIC fiber's effect no longer includes its higher price, because `monthly_charges` is in the model too.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8 · The test set: one final, honest score
# MAGIC
# MAGIC Everything so far, the hyperparameters and the threshold, was chosen without looking at these rows. So this is our
# MAGIC best estimate of how the model will do on customers it has never seen. We look **once** and do not go back to change
# MAGIC anything because of it, or it stops being a fair test. If test results are close to validation results, the model
# MAGIC generalizes. A big drop would mean we overfit our choices to the validation rows.

# COMMAND ----------

test_scored = add_churn_probability(best_model.transform(test))
test_metrics = evaluate(test_scored, LABEL_COL, PROBABILITY_COL, THRESHOLD, BETA)

side_by_side = pd.DataFrame({"validation": val_metrics, "test": test_metrics}).T
display(side_by_side.rename(columns={"f_beta": f"f{BETA:g}"}).round(3).reset_index(names="split"))

fig_cm_test = plot_confusion_matrix(test_metrics, f"Test set · threshold {THRESHOLD:.2f}")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 9 · Record everything in MLflow
# MAGIC
# MAGIC **Concept: experiment tracking.** Without it, "which settings gave 0.65 last Tuesday?" has no answer. MLflow stores:
# MAGIC
# MAGIC | Term | Meaning | Here |
# MAGIC |---|---|---|
# MAGIC | **Experiment** | A folder of related runs | `/Users/<you>/customer-churn-prediction` |
# MAGIC | **Run** | One training attempt | `logistic_regression` |
# MAGIC | **Parameters** | The inputs and settings | Data version, class weights, best hyperparameters, threshold |
# MAGIC | **Metrics** | The numbers that came out | CV, validation and test scores |
# MAGIC | **Artifacts** | Files | Charts, the CV table, the threshold table, coefficients |
# MAGIC | **Model** | The fitted pipeline, preprocessing included, with its *signature* (expected input columns and types). Its `prediction` column uses our tuned threshold | Registered in Unity Catalog in notebook 08 |
# MAGIC
# MAGIC Logging the Silver table **version** makes the run reproducible: Delta time travel can return exactly the rows it
# MAGIC was trained on. Notebook 07 compares the three model runs side by side.

# COMMAND ----------

experiment_path = set_experiment(spark, cfg.section("mlflow")["experiment_name"])

with mlflow.start_run(run_name="logistic_regression") as run:
    mlflow.set_tags(
        {
            "model_type": "logistic_regression",
            "project_stage": "1.4",
            "decision_threshold": f"{THRESHOLD:.2f}",
        }
    )
    mlflow.log_params(
        {
            "model_type": "logistic_regression",
            "data_table": MODEL_INPUT_TABLE,
            "data_version": data_version,
            "train_rows": train_rows,
            "validation_rows": validation_rows,
            "test_rows": test_rows,
            "num_features": len(names),
            "class_weight_stayer": round(weights[0], 4),
            "class_weight_churner": round(weights[1], 4),
            "cv_folds": TRAINING["cv_folds"],
            "cv_metric": TRAINING["cv_metric"],
            "grid_size": len(grid),
            "max_iter": LR_CONFIG["max_iter"],
            **best_params,
            "threshold_beta": BETA,
            "decision_threshold": THRESHOLD,
            "seed": cfg.seed,
        }
    )
    mlflow.log_metrics(
        {
            "cv_pr_auc": float(results.loc[0, "cv_mean"]),
            "cv_pr_auc_std": float(results.loc[0, "cv_std"]),
            **metrics_for_mlflow("val", val_metrics, BETA),
            **metrics_for_mlflow("test", test_metrics, BETA),
        }
    )
    mlflow.log_text(results.to_csv(index=False), "tables/cv_results.csv")
    mlflow.log_text(val_thresholds.to_csv(index=False), "tables/validation_thresholds.csv")
    mlflow.log_text(coefficients.to_csv(index=False), "tables/coefficients.csv")
    for file_name, figure in {
        "threshold_tradeoff": fig_threshold,
        "confusion_matrix_validation": fig_cm_validation,
        "confusion_matrix_test": fig_cm_test,
        "roc_pr_curves_validation": fig_curves,
        "coefficients": fig_coefficients,
    }.items():
        mlflow.log_figure(figure, f"plots/{file_name}.png")
    # The model's own "prediction" column should apply our threshold, not the default 0.5.
    lr_model.setThreshold(THRESHOLD)
    model_uri = log_spark_model(best_model, train.limit(100), [*CATEGORICAL, *NUMERIC])
    RUN_ID = run.info.run_id

plt.close("all")
print(f"Experiment: {experiment_path}")
print(f"Run ID:     {RUN_ID}")
print(f"Model URI:  {model_uri}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## What we learned
# MAGIC
# MAGIC - The **baseline** to beat is now on record: its validation and test PR AUC, and recall and precision at its threshold.
# MAGIC - Its probabilities **rank** customers well above random, and its coefficients explain **why** each customer scores high.
# MAGIC - Its limit: it adds effects up. It cannot see, on its own, that add-ons matter only for internet customers, or that
# MAGIC   fiber plus month-to-month is worse than the sum of the two.
# MAGIC
# MAGIC **Next:** `05_random_forest` learns those combinations with decision trees, and we compare it with this baseline.
# MAGIC
# MAGIC To look around in the MLflow UI: **Experiments** in the left sidebar → `customer-churn-prediction` → the
# MAGIC `logistic_regression` run. Charts and tables are under **Artifacts**.
# MAGIC
# MAGIC The cell below prints a short summary of this run.

# COMMAND ----------

top = coefficients.sort_values("coefficient")
f_name = f"F{BETA:g}"


def line(metrics: dict[str, float]) -> str:
    return (
        f"ROC AUC {metrics['roc_auc']:.3f} | PR AUC {metrics['pr_auc']:.3f} | precision {metrics['precision']:.3f} | "
        f"recall {metrics['recall']:.3f} | {f_name} {metrics['f_beta']:.3f} | accuracy {metrics['accuracy']:.3f}"
    )


print("=== 04_logistic_regression summary ===")
print(f"data                    : {MODEL_INPUT_TABLE} v{data_version}")
print(f"rows train/val/test     : {train_rows} / {validation_rows} / {test_rows}")
print(f"class weights stay/churn: {weights[0]:.3f} / {weights[1]:.3f}")
print(
    f"features                : {len(names)} ({len(names) - len(NUMERIC)} indicators + {len(NUMERIC)} numeric)"
)
print(f"best regParam / alpha   : {best_params['reg_param']} / {best_params['elastic_net_param']}")
print(f"cv PR AUC               : {results.loc[0, 'cv_mean']:.4f} ± {results.loc[0, 'cv_std']:.4f}")
print(f"threshold (best {f_name} val): {THRESHOLD:.2f}")
print(
    f"validation @0.50        : precision {val_at_default['precision']:.3f} | recall {val_at_default['recall']:.3f}"
)
print(f"validation @{THRESHOLD:.2f}        : {line(val_metrics)}")
print(f"test       @{THRESHOLD:.2f}        : {line(test_metrics)}")
print(
    f"test confusion          : TP {test_metrics['tp']} | FP {test_metrics['fp']} | "
    f"FN {test_metrics['fn']} | TN {test_metrics['tn']}"
)
print(f"zeroed by L1            : {zeroed} of {len(names)}")
print(
    "raises churn most       : "
    + ", ".join(f"{r.feature} ({r.coefficient:+.2f})" for r in top.tail(4)[::-1].itertuples())
)
print(
    "lowers churn most       : "
    + ", ".join(f"{r.feature} ({r.coefficient:+.2f})" for r in top.head(4).itertuples())
)
for label, ratio in contrasts.items():
    print(f"odds ratio {label:<40}: {ratio:.2f}")
print(f"mlflow run              : {RUN_ID} in {experiment_path}")

for df in (train, validation, val_scored):
    df.unpersist()
