"""Delta table helpers shared by every notebook that writes a table (01, 03, 07, 09 and 10)."""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession

from churn.utils.logger import get_logger

log = get_logger(__name__)


def _set_comment(spark: SparkSession, full_name: str, comment: str | None) -> None:
    """Attach a description to the table, shown in Catalog Explorer."""
    if comment:
        escaped = comment.replace("'", "\\'")
        spark.sql(f"COMMENT ON TABLE {full_name} IS '{escaped}'")


def write_delta_table(df: DataFrame, full_name: str, comment: str | None = None) -> int:
    """Overwrite a Delta table and return its row count.

    Overwrite makes the load idempotent: re-running produces the same table,
    and Delta keeps the previous version for time travel if needed.
    """
    (df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(full_name))
    spark = df.sparkSession
    _set_comment(spark, full_name, comment)
    rows = spark.table(full_name).count()
    log.info("Wrote %s rows to %s", rows, full_name)
    return rows


def table_version(spark: SparkSession, full_name: str) -> int:
    """Latest Delta version number of a table. Useful for recording exactly which data a step used."""
    return int(spark.sql(f"DESCRIBE HISTORY {full_name} LIMIT 1").first()["version"])


def write_delta_replace_where(
    df: DataFrame, full_name: str, condition: str, comment: str | None = None
) -> int:
    """Replace only the rows matching `condition` (e.g. today's scoring date), keeping all other rows.

    Re-running for the same day replaces that day's rows instead of duplicating them, while
    earlier days stay as history. The first run simply creates the table.
    """
    spark = df.sparkSession
    writer = df.write.format("delta").mode("overwrite")
    if spark.catalog.tableExists(full_name):
        writer = writer.option("replaceWhere", condition)
    writer.saveAsTable(full_name)
    _set_comment(spark, full_name, comment)
    rows = spark.table(full_name).where(condition).count()
    log.info("Wrote %s rows to %s where %s", rows, full_name, condition)
    return rows


def append_delta_table(df: DataFrame, full_name: str, comment: str | None = None) -> int:
    """Add rows to a Delta table, creating it on first use, and return how many rows were added.

    For logs that grow with every run, such as data quality results: nothing is replaced,
    so the table keeps the full history.
    """
    rows = df.count()
    df.write.format("delta").mode("append").saveAsTable(full_name)
    _set_comment(df.sparkSession, full_name, comment)
    log.info("Appended %s rows to %s", rows, full_name)
    return rows
