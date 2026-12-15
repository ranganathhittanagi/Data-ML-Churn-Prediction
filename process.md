# Process: how data flows through the churn project

This document follows the data from one CSV file to a ranked list of customers the retention team should call. For setup and commands, see the [README](README.md). The diagrams are drawn by `docs/make_diagrams.py` (`python docs/make_diagrams.py` to regenerate). Each notebook explains its ML concepts in detail; this page shows how the pieces fit together.

## The big picture

![Data flow: CSV to Bronze, Silver, three models, MLflow, model registry, Gold predictions and the dashboard, with two quality gates](docs/images/architecture.png)

The flow has three parts:

1. **Data preparation** (Bronze, Silver). Turns a raw file into clean, model-ready rows.
2. **Training and selection** (MLflow, registry). Trains three models, picks one and gives it a stable name.
3. **Scoring and consumption** (Gold, dashboard). Scores current customers and shows who to contact.

Two Databricks jobs run these steps. Quality gates sit at the two points where bad data would do the most damage.

## Step by step

### 1. Ingest: CSV to Bronze (notebook 01)

| | |
|---|---|
| **In** | `Telco-Customer-Churn.csv`, downloaded into a Unity Catalog Volume if it is missing |
| **Out** | `bronze.telco_customers_raw`: 7,043 rows, every column kept as text |
| **Added columns** | `_ingested_at`, `_source_file`, `_corrupt_record` |

Bronze is an exact, auditable copy of the source. The header is checked against the expected 21 columns before anything is read. All columns are read as strings, so a malformed value can't silently turn into a null. Any line that can't be parsed lands in `_corrupt_record` instead of being dropped. The load is a full overwrite, so re-running is safe.

### 2. Explore (notebook 02, reads only)

Not part of the jobs. It profiles Bronze and records decisions that notebook 03 applies:
- About 26.5% of customers churn. That imbalance shapes the split, the class weights and the metrics.
- Contract type, tenure and payment method are the strongest churn signals.
- Eleven new customers have a blank `TotalCharges`.
- "No internet service" duplicates information that `InternetService` already holds.

### 3. Prepare: Bronze to Silver (notebook 03)

| Table | Grain | Contents |
|---|---|---|
| `silver.telco_customers` | One row per customer | Typed, cleaned business record with snake_case names and `churn` as 1/0 |
| `silver.telco_model_input` | One row per customer | `customer_id`, 16 categorical and 5 numeric features, the `churn` label and a fixed `split` column |

Main transformations:
- **Typing and cleaning.** Text is trimmed. A blank `TotalCharges` becomes 0 only when tenure is 0, because those customers have not been billed yet. "No internet service" and "No phone service" become "No". Duplicate IDs are dropped.
- **Row-level features only.** `tenure_group` and `num_addon_services` each use one row at a time, so nothing learned from other customers leaks into a row.
- **Encoding is not done here.** One-hot encoding and scaling learn from data, so they live inside each model's pipeline and are fit on training rows only.
- **A stored, stratified split.** 70 / 15 / 15 train / validation / test, stratified by the label and assigned with a stable hash. Each split keeps the 26.5% churn rate. Storing the split as a column means all three models see exactly the same rows.

Guard rails stop the write if any column has a null or a customer appears twice.

### 4. Quality gate: training data (notebook 10, `stage = training_data`)

These checks run on `silver.telco_model_input` before any model trains:

| Check | Severity |
|---|---|
| At least 1,000 training rows | critical |
| No null feature, label or split | critical |
| Label is 0 or 1 | critical |
| Split shares within 2 points of 70 / 15 / 15 | critical |
| Churn rate between 15% and 40% in every split | warning |

A failed critical check fails the task. The three training tasks are then skipped, so the current champion stays in place. Every result, pass or fail, is appended to `gold.telco_dq_results`.

### 5. Train: three models in parallel (notebooks 04, 05, 06)

All three read the same rows and follow the same recipe, so their scores are comparable:

![The training recipe: cross-validation on train rows, refit, threshold on validation rows, score test rows once, log to MLflow](docs/images/training_recipe.png)

| Notebook | Model | Library | What it teaches |
|---|---|---|---|
| 04 | Logistic Regression | Spark MLlib | Baseline model, log-odds, regularization, odds ratios |
| 05 | Random Forest | Spark MLlib | Decision trees, bagging, feature importance |
| 06 | XGBoost | `xgboost` with a scikit-learn pipeline, on the driver | Boosting, learning rate, shallow trees |

- **Imbalance.** Logistic Regression and Random Forest use class weights. XGBoost uses `scale_pos_weight`.
- **Why PR AUC for tuning.** With imbalanced data it is a more honest measure than accuracy or ROC AUC.
- **Why F2 for the threshold.** F2 counts recall twice as much as precision. Missing a churner costs more than an unneeded retention offer.

Each model is logged with its preprocessing included, so it takes the raw Silver feature columns directly.

### 6. Compare and choose a champion (notebook 07)

| | |
|---|---|
| **In** | The latest finished MLflow run of each model |
| **Out** | `gold.telco_model_metrics`: validation and test metrics, an illustrative cost, and `is_champion` |

The champion is the model with the best **validation F2**, with ties broken by validation PR AUC. Test scores are shown but never used to choose; otherwise the test set would become a second validation set. A simple cost model makes the trade-off concrete: `missed churners × 500 + offers sent × 50`.

### 7. Register (notebook 08)

The champion's MLflow run is registered as a new version of the Unity Catalog model `gold.telco_churn_model`. The `champion` **alias** then moves to that version.

The alias is the contract between training and scoring. Inference always loads `models:/…/telco_churn_model@champion`, so promoting a new model or rolling back to an old one means moving the alias, with no code change. The version also carries its decision threshold and source run as tags.

### 8. Score: batch inference (notebook 09)

| | |
|---|---|
| **In** | The `champion` model, plus current customers from `silver.telco_model_input` (`churn = 0`; those who left can't be retained) |
| **Out** | `gold.telco_churn_predictions`: one row per customer per `scoring_date` |

Columns written:
- `churn_probability`
- `predicted_churn`: 1 when the score is at or above the champion's threshold
- `risk_band`: **High** ≥ 0.70, **Medium** ≥ 0.40, **Low** below that
- The model name, version and type, and the scoring date

Spark models score in parallel. The XGBoost model scores on the driver, which is fine for thousands of rows. Writes use Delta `replaceWhere` on `scoring_date`, so re-running on the same day replaces that day's rows while earlier days remain as history.

### 9. Quality gate: predictions (notebook 10, `stage = predictions`)

These checks run on the latest scoring date:

| Check | Severity |
|---|---|
| One row per current customer, with none missing and none duplicated | critical |
| Probability between 0 and 1 | critical |
| Every risk band has at least one customer | warning |

The predictions are already written when this runs, so the gate alerts by failing the job run (with an email) rather than blocking the rows.

### 10. Consume: the dashboard

The AI/BI dashboard reads the Gold and Silver tables on a SQL warehouse:

| Page | Shows | Source |
|---|---|---|
| Churn risk | Customers scored, flagged, and counted per risk band | `gold.telco_churn_predictions` (latest date) |
| | Churn rate by contract, tenure group and payment method | `silver.telco_model_input` |
| | Top 25 customers to contact | predictions joined with `silver.telco_customers` |
| Model and data quality | The three models side by side | `gold.telco_model_metrics` |
| | Latest quality checks per stage | `gold.telco_dq_results` |

## Orchestration: the two jobs

![The churn-training and churn-inference jobs and their tasks, linked only by the champion alias](docs/images/jobs.png)

| | `churn-training` | `churn-inference` |
|---|---|---|
| Purpose | Rebuild the data, retrain, choose and register a champion | Score current customers with the champion |
| Trigger | On demand | Weekly schedule (Mondays 06:00 UTC), deployed paused |
| Tasks | 8: one per notebook, with the three models in parallel | 2 |
| Rough duration | 25–50 minutes | 5–15 minutes |

**What the two jobs share.**
- **Compute.** Serverless jobs compute in standard (lower-cost) mode.
- **Run limits.** One run at a time, no automatic retries, and an email on failure.
- **How they connect.** Only through the `champion` alias. Retraining never requires a change to the inference job.

## Where things live

| Asset | Location | Written by | Write mode |
|---|---|---|---|
| Raw file | `/Volumes/<catalog>/bronze/raw_data/telco_churn/` | 01 | Downloaded once |
| `bronze.telco_customers_raw` | Delta table | 01 | Overwrite |
| `silver.telco_customers` | Delta table | 03 | Overwrite |
| `silver.telco_model_input` | Delta table | 03 | Overwrite |
| Training runs | MLflow experiment `/Users/<you>/customer-churn-prediction` | 04, 05, 06 | New run each time |
| `gold.telco_model_metrics` | Delta table | 07 | Overwrite |
| `gold.telco_churn_model` | Unity Catalog model, alias `champion` | 08 | New version each time |
| `gold.telco_churn_predictions` | Delta table | 09 | Replace that scoring date |
| `gold.telco_dq_results` | Delta table | 10 | Append |

Every name, path, threshold and rule comes from `config/config.yaml`, so notebooks never hard-code them.

## Known limitations

- **One snapshot.** The dataset has no history, so features cannot be built "as of" a date before the outcome. The same customers are both trained on and scored. A production system would score new data each period and compare predictions with what actually happened.
- **Scores rank rather than predict.** Class weights push scores upward, so treat them as a ranking, not as calibrated probabilities.
- **Rules, not monitoring.** The quality gates catch broken data. They don't track gradual drift in feature distributions.
