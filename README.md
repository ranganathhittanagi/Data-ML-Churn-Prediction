# Customer Churn Prediction on Databricks

An end-to-end machine learning project that predicts which telecom customers are likely to leave. It uses the IBM Telco Customer Churn dataset, PySpark, Delta Lake, Spark MLlib, MLflow and Unity Catalog, deployed as a Databricks Asset Bundle.

The project doubles as a learning path. Each notebook explains the ML concept it uses right before the code that uses it.

**How the data flows, step by step:** [process.md](process.md).

## Architecture

<img width="1388" height="687" alt="image" src="https://github.com/user-attachments/assets/05fa5cf8-551c-4343-b777-afe68c08171e" />



| Layer | Table | Contents |
|---|---|---|
| Bronze | `<catalog>.bronze.telco_customers_raw` | Raw CSV rows as strings, plus ingestion metadata |
| Silver | `<catalog>.silver.telco_customers` | Typed, cleaned and de-duplicated customers |
| Silver | `<catalog>.silver.telco_model_input` | Engineered features and a fixed train/validation/test split |
| Gold | `<catalog>.gold.telco_model_metrics` | Validation and test metrics of each model, champion flagged |
| Gold | `<catalog>.gold.telco_churn_predictions` | Churn score, flag and risk band per current customer and scoring date |
| Gold | `<catalog>.gold.telco_dq_results` | Data quality results for the ML steps: one row per check per run |
| Model | `<catalog>.gold.telco_churn_model` | Unity Catalog model; the `champion` alias marks the version in use |

`<catalog>` is `workspace` by default (see [Configuration](#configuration)). Tables use a `telco_` prefix so they cannot clash with other tables in a shared catalog.

## How the project is built up

| Part | What it adds | Notebooks and resources |
|---|---|---|
| 1. Notebooks | The full ML workflow, one notebook per step, each explaining its concepts | `01` to `09` |
| 2. Jobs and dashboard | The notebooks chained into a training job and an inference job, plus an AI/BI dashboard | `resources/`, `dashboards/` |
| 3. Data quality | Checks that stop a job before bad data reaches a model or the business | `10_data_quality` |

For the data flow end to end, see [process.md](process.md).

## Results

From one run on the IBM Telco data (7,043 customers, 26.5% churn; split 4,931 / 1,056 / 1,056). Thresholds are tuned for F2, which weights recall twice as much as precision.

| Model | Threshold | Validation PR AUC | Validation recall | Validation precision | Validation F2 | Test F2 |
|---|---|---|---|---|---|---|
| **Logistic Regression** (champion) | 0.38 | 0.665 | 0.932 | 0.471 | **0.780** | 0.744 |
| Random Forest | 0.31 | 0.671 | 0.914 | 0.479 | 0.774 | 0.754 |
| XGBoost | 0.38 | 0.679 | 0.925 | 0.468 | 0.774 | 0.748 |

The three models are within noise of each other on 1,056 validation customers. The simplest, most explainable model wins on the business metric, which is a common and useful outcome.

## Project layout

```
customer-churn-prediction/
├── databricks.yml            # bundle: target, workspace, variables
├── resources/                # dev cluster, the two jobs, the dashboard
├── dashboards/               # AI/BI dashboard definition (.lvdash.json)
├── docs/                     # diagrams used in process.md, and the script that draws them
├── config/config.yaml        # every table name, path, seed, setting and data quality threshold
├── notebooks/                # 01_… to 10_…, Databricks source format
├── src/churn/                # code shared by two or more notebooks
│   ├── utils/                # config, logging, Spark and Delta helpers
│   ├── data/                 # schema, ingestion
│   ├── features/             # row-level features, preprocessing pipeline, train/validation/test split
│   ├── models/               # shared trainer; each model's own code stays in its notebook
│   └── evaluation/           # metrics, threshold tuning, plots
├── data/README.md            # dataset source and manual upload fallback
└── tests/                    # deferred
```

## Compute and cost

Costs are rough on-demand estimates.

| Compute | Used for | Size | Rough cost | How cost is kept down |
|---|---|---|---|---|
| Serverless notebook compute | Running notebooks on their own | Managed by Databricks | Billed only while running, no start-up wait | Recommended for the notebooks |
| Dev cluster `churn-ml-dev` (optional) | Running notebooks on their own | Single node m5d.large, 2 cores, 8 GB, Runtime 17.3 LTS ML | About $0.30 per running hour | Starts only when you attach a notebook. Auto-stops after 10 idle minutes. Not used by the jobs |
| Serverless jobs compute, standard mode | Both jobs | Managed by Databricks | Billed only while a task runs. A rough guess is $1 to $3 per training run and well under $1 per inference run | Standard mode is the cheaper serverless mode. No retries, one run at a time, inference schedule paused |
| SQL warehouse | The dashboard | 2X-Small serverless | Billed per second while running | Runs only while someone views the dashboard. Stops after 5 idle minutes |

If you use the dev cluster, terminate it when you finish (Compute → `[dev <you>] churn-ml-dev` → Terminate). It keeps its configuration and restarts the next time you attach a notebook.

## What runs where

| Task | Local laptop | Databricks |
|---|---|---|
| Edit code, lint with `ruff` | Yes | |
| `databricks bundle validate` | Yes, read-only | |
| `databricks bundle deploy` | Yes. It syncs code and creates or updates the jobs, dashboard and cluster | |
| Every notebook, and any `src/churn` code that uses Spark or MLflow | | Yes, on serverless compute, on its own or through the jobs |

No local Spark or Java is needed.

## Prerequisites

1. **A Databricks workspace** with Unity Catalog and serverless compute.
2. **Databricks CLI**, a recent version: this project was validated with v1.28 ([install guide](https://docs.databricks.com/dev-tools/cli/install.html)), logged in with OAuth:

   ```bash
   databricks auth login --host https://<your-workspace>.cloud.databricks.com
   ```

3. **Catalog, schemas and Volume.** The project uses the catalog `workspace` (the default in Databricks Free Edition and new workspaces). Create the schemas and the raw-data Volume once, for example in a SQL editor:

   ```sql
   CREATE SCHEMA IF NOT EXISTS workspace.bronze;
   CREATE SCHEMA IF NOT EXISTS workspace.silver;
   CREATE SCHEMA IF NOT EXISTS workspace.gold;
   CREATE VOLUME IF NOT EXISTS workspace.bronze.raw_data;
   ```

4. **Your own settings, kept out of git.**
   - **Workspace:** comes from your CLI login. Set `export DATABRICKS_CONFIG_PROFILE=<your-profile>`, or add `-p <your-profile>` to each `databricks` command.
   - **SQL warehouse for the dashboard:** create `.databricks/bundle/dev/variable-overrides.json` containing `{"warehouse_id": "<your-warehouse-id>"}`.
   - **A different catalog (optional):** copy `config/config.local.yaml.example` to `config/config.local.yaml` and set `unity_catalog.catalog`. Add `"catalog": "<your-catalog>"` to the same `variable-overrides.json` so the dashboard reads from it too.

   Both files are git-ignored. `config.local.yaml` is still deployed with the bundle, so notebooks and jobs use it.

   You also need `USE CATALOG`, plus `CREATE TABLE`, `CREATE MODEL` and `READ/WRITE VOLUME` (or ownership) on the three schemas.

5. **Optional local tooling** for linting and editor autocomplete:

   ```bash
   uv venv .venv --python 3.12
   uv pip install -r requirements.txt
   .venv/bin/ruff check .
   ```

## Running a notebook on its own

1. **Deploy the latest code.** This syncs files and creates or updates the resources. It starts no compute.

   ```bash
   cd customer-churn-prediction
   databricks bundle deploy -t dev
   ```

2. **Open the notebook** in the Databricks UI. Go to Workspace, then Users, then your user folder, then `.bundle/customer_churn_prediction/dev/files/notebooks`.
3. **Attach** serverless compute (or the optional dev cluster) and choose **Run all**. The first cell adds `src/` to the Python path, so `import churn` works.
4. **Read the summary.** Every notebook ends with a cell that prints the key numbers of the run.

Run them in order, `01` to `09`. Notebook `10` runs inside the jobs, or on its own with the `stage` widget.

## Notebooks

| Notebook | Reads | Writes | What it teaches |
|---|---|---|---|
| `01_data_ingestion` | CSV in the Volume, downloaded if missing | `bronze.telco_customers_raw` | Volumes, explicit schemas, header checks, idempotent Delta loads |
| `02_data_exploration` | `bronze.telco_customers_raw` | Nothing | Missing values, class imbalance, churn rate and lift, correlation, multicollinearity |
| `03_data_preparation` | `bronze.telco_customers_raw` | `silver.telco_customers`, `silver.telco_model_input` | Silver contracts, data leakage, row-level feature engineering, stratified train/validation/test split |
| `04_logistic_regression` | `silver.telco_model_input` | One MLflow run in `/Users/<you>/customer-churn-prediction` | Pipelines, one-hot encoding, scaling, sigmoid and log-odds, regularization, cross-validation, PR AUC, threshold tuning with F2, odds ratios |
| `05_random_forest` | `silver.telco_model_input` | One MLflow run | Decision trees, Gini impurity, bagging, feature subsampling, feature importance |
| `06_xgboost` | `silver.telco_model_input` | One MLflow run | Boosting, gradients, learning rate, shallow trees, `scale_pos_weight` |
| `07_model_comparison` | MLflow runs | `gold.telco_model_metrics` | Comparing models fairly, cost of errors, choosing a champion on validation only |
| `08_model_registration` | `gold.telco_model_metrics` | UC model `gold.telco_churn_model` | Registry, versions, the `champion` alias, promotion and rollback |
| `09_batch_inference` | Champion model, `silver.telco_model_input` | `gold.telco_churn_predictions` | Loading by alias, batch scoring, decision threshold, risk bands |
| `10_data_quality` | `silver.telco_model_input` or `gold.telco_churn_predictions`, chosen by the `stage` widget | `gold.telco_dq_results` (appended) | Checks that protect a model, critical vs warning severities, quality gates in a job |

## Running the jobs and the dashboard

Everything is defined in the bundle: `resources/churn_jobs.yml`, `resources/churn_dashboard.yml` and `dashboards/churn_overview.lvdash.json`.

```
churn-training : 01 ingest → 03 prepare → check training data → 04 | 05 | 06 (parallel) → 07 compare → 08 register
churn-inference: 09 batch inference → check predictions          (weekly schedule, paused)
```

The two check tasks run `10_data_quality` with a different `stage`. They only cover what the models need; Bronze and Silver keep the guard rails already in notebooks 01 and 03.

| Stage | Checks (critical unless marked) |
|---|---|
| `training_data`, before training | Enough training rows; no null feature, label or split; label is 0 or 1; split shares near 70/15/15; churn rate per split between 15% and 40% (warning) |
| `predictions`, after scoring | One row per current customer; probability between 0 and 1; every risk band has customers (warning) |

A failed critical check fails that task, the tasks after it are skipped, and you get an email.

1. **Deploy.** This creates both jobs and the dashboard. It runs nothing.

   ```bash
   cd customer-churn-prediction
   databricks bundle deploy -t dev
   ```

2. **Run training**, then **run inference**. Each command waits and prints the run URL and the result. You can also choose **Run now** on the job's page under Jobs & Pipelines.

   ```bash
   databricks bundle run churn_training -t dev
   databricks bundle run churn_inference -t dev
   ```

3. **Open the dashboard.** Go to Dashboards and open `[dev <you>] Customer churn overview`. The data quality section fills in after the first job run.

Each training run logs three new MLflow runs, registers the winning run as a new model version, and moves the `champion` alias to it. The old version stays, so you can roll back by moving the alias (see notebook 08). Re-running inference on the same day replaces that day's predictions.

**To change the dashboard layout,** edit it in the UI, then pull the change back into the repo:

```bash
databricks bundle generate dashboard --resource churn_overview -t dev --force
```

## Configuration

All data locations and settings live in `config/config.yaml`. Code reads them through `churn.utils.load_config()`:

```python
from churn.utils import load_config
cfg = load_config()
cfg.table("bronze_customers")   # "workspace.bronze.telco_customers_raw"
cfg.source_file                 # "/Volumes/workspace/bronze/raw_data/telco_churn/Telco-Customer-Churn.csv"
```

If `config/config.local.yaml` exists, its values override `config.yaml` key by key. That is how you point the project at another catalog without changing tracked files.
