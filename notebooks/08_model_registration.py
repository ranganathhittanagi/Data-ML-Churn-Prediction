# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · Register the champion in Unity Catalog
# MAGIC
# MAGIC **Pipeline position:** Raw CSV → Bronze → Silver → Features → Model → **Registry** → Gold
# MAGIC
# MAGIC | | |
# MAGIC |---|---|
# MAGIC | **Reads** | `gold.telco_model_metrics` (the champion chosen by notebook 07) |
# MAGIC | **Writes** | The Unity Catalog model `<catalog>.gold.telco_churn_model`: a new version and the `champion` alias |
# MAGIC | **Runs as** | Task `register_champion` of the `churn-training` job, or on its own |
# MAGIC
# MAGIC Safe to re-run: the same MLflow run is never registered twice.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Versions and the `champion` alias, explained
# MAGIC
# MAGIC An MLflow **run** holds a trained model, but a run ID is not something an inference job should hard-code.
# MAGIC The **Unity Catalog model registry** gives models a governed home, named like a table: `catalog.schema.model`.
# MAGIC
# MAGIC | Term | What it is | Analogy |
# MAGIC |---|---|---|
# MAGIC | **Registered model** | A named container: `<catalog>.gold.telco_churn_model` | A product name |
# MAGIC | **Version** | One registered copy of a trained model: 1, 2, 3… Never changes once created | A software release |
# MAGIC | **Alias** | A movable name pointing at one version, here **`champion`** | A "latest stable" download link |
# MAGIC | **Tags** | Notes on a version, such as its decision threshold | Release notes |
# MAGIC
# MAGIC **Why an alias?** Notebook 09 loads `models:/…telco_churn_model@champion`, never "version 3". So:
# MAGIC - **Promotion:** when a better model arrives, register it as version 4 and move `champion` to it. Inference picks it up
# MAGIC   on its next run, with no code change.
# MAGIC - **Rollback:** if version 4 misbehaves, move `champion` back to version 3. One call, instant, and version 4 is kept for
# MAGIC   investigation.
# MAGIC
# MAGIC Unity Catalog also records **lineage** (which run and data produced the model) and **permissions** (who may use it),
# MAGIC just as for tables.
# MAGIC
# MAGIC The decision threshold is stored as a **tag** on the version, because it belongs to that exact model: a retrained
# MAGIC model may need a different threshold.

# COMMAND ----------

import os
import sys

SRC_PATH = os.path.abspath(os.path.join(os.getcwd(), "..", "src"))
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

# COMMAND ----------

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from churn.utils import get_logger, load_config

cfg = load_config()
log = get_logger("08_model_registration", cfg.log_level)

REGISTRY = cfg.section("registry")
MODEL_NAME = f"{cfg.schema(REGISTRY['layer'])}.{REGISTRY['model_name']}"
ALIAS = REGISTRY["alias"]
METRICS_TABLE = cfg.table("gold_model_metrics")
F_NAME = f"f{float(cfg.section('training')['threshold_beta']):g}"  # "f2"

mlflow.set_registry_uri("databricks-uc")  # register in Unity Catalog
client = MlflowClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Which run won?

# COMMAND ----------

champion = spark.table(METRICS_TABLE).filter("is_champion").first()
if champion is None:
    raise RuntimeError(f"No champion in {METRICS_TABLE}. Run notebook 07 first.")
print(
    f"Champion: {champion['model_type']} | run {champion['run_id']} | threshold {champion['decision_threshold']:.2f}"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Register it as a new version (unless it already is one)

# COMMAND ----------


def versions_of(name: str) -> list:
    """All versions of a registered model; an empty list if the model does not exist yet."""
    try:
        return list(client.search_model_versions(f"name = '{name}'"))
    except MlflowException:
        return []


already = [v for v in versions_of(MODEL_NAME) if v.run_id == champion["run_id"]]
if already:
    version = max(already, key=lambda v: int(v.version)).version
    print(f"Run already registered as version {version}; not registering it again.")
else:
    registered = mlflow.register_model(f"runs:/{champion['run_id']}/model", MODEL_NAME)
    version = registered.version
    print(f"Registered {MODEL_NAME} version {version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Tag the version, then point `champion` at it

# COMMAND ----------

version_tags = {
    "model_type": champion["model_type"],
    "decision_threshold": f"{champion['decision_threshold']:.2f}",
    "validation_pr_auc": f"{champion['val_pr_auc']:.4f}",
    f"validation_{F_NAME}": f"{champion[f'val_{F_NAME}']:.4f}",
    "source_run_id": champion["run_id"],
}
for key, value in version_tags.items():
    client.set_model_version_tag(MODEL_NAME, version, key, value)

client.update_registered_model(
    MODEL_NAME,
    description=(
        "Telco customer churn classifier. Input: the feature columns of silver.telco_model_input. "
        f"The '{ALIAS}' alias points at the version batch inference uses; each version's decision_threshold "
        "tag holds the probability above which a customer is flagged."
    ),
)
client.set_registered_model_alias(MODEL_NAME, ALIAS, version)
print(f"Alias '{ALIAS}' -> version {version}")

# COMMAND ----------

# MAGIC %md
# MAGIC **How rollback would look** (not run here): move the alias back to an earlier version.
# MAGIC
# MAGIC ```python
# MAGIC client.set_registered_model_alias(MODEL_NAME, "champion", "<previous version>")
# MAGIC ```
# MAGIC
# MAGIC To look around in the UI: **Catalog** → your catalog → `gold` → **Models** → `telco_churn_model`.

# COMMAND ----------

# MAGIC %md
# MAGIC **Next:** `09_batch_inference`. The cell below prints a short summary of this run.

# COMMAND ----------

# search results can omit tags and aliases, so fetch each version in full (there are only a few)
details = [client.get_model_version(MODEL_NAME, v.version) for v in versions_of(MODEL_NAME)]
all_versions = pd.DataFrame(
    [
        {
            "version": int(v.version),
            "model_type": (v.tags or {}).get("model_type"),
            "decision_threshold": (v.tags or {}).get("decision_threshold"),
            "aliases": ", ".join(getattr(v, "aliases", None) or []),
            "run_id": v.run_id,
        }
        for v in details
    ]
).sort_values("version")
display(all_versions)

current = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
print("=== 08_model_registration summary ===")
print(f"model               : {MODEL_NAME}")
print(f"{ALIAS:<20}: version {current.version} ({current.tags.get('model_type')}, run {current.run_id})")
print(f"decision threshold  : {current.tags.get('decision_threshold')}")
print(f"versions registered : {len(all_versions)}")
