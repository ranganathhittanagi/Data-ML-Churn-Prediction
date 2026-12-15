"""Customer churn prediction on Databricks: reusable library code.

Subpackages:
    utils       configuration, logging, Spark helpers
    data        ingestion, schema validation
    features    feature engineering, preprocessing pipelines, train/val/test split
    models      model trainers built on one shared training routine
    evaluation  metrics, threshold tuning, plots
    inference   batch scoring
"""

__version__ = "0.1.0"
