"""Spark session helpers shared by all modules.

On Databricks a SparkSession already exists; library code should reuse it
rather than build its own, so we never hard-code cluster settings here.
"""

from __future__ import annotations

from pyspark.sql import SparkSession


def get_spark() -> SparkSession:
    """Return the active SparkSession, creating one only when none exists."""
    active = SparkSession.getActiveSession()
    return active if active is not None else SparkSession.builder.getOrCreate()


def table_exists(spark: SparkSession, full_name: str) -> bool:
    """True if a Unity Catalog table exists (name is catalog.schema.table)."""
    return spark.catalog.tableExists(full_name)
