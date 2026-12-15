"""Land the raw file and read it with the contract schema. Writing uses churn.utils.delta."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.error
import urllib.request

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from churn.data.schema import CORRUPT_RECORD_COL, bronze_read_schema
from churn.utils.config import ChurnConfig
from churn.utils.logger import get_logger

log = get_logger(__name__)

_DOWNLOAD_TIMEOUT_SECONDS = 60


class IngestionError(RuntimeError):
    """Raised when the raw file cannot be obtained or read."""


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_source_file(cfg: ChurnConfig, force_download: bool = False) -> str:
    """Make sure the raw CSV is in the Unity Catalog Volume; download it if not.

    The download goes to local disk first and is copied into the Volume only
    when complete, so a dropped connection never leaves a half-written file
    that the next run would mistake for real data.

    Returns:
        The Volume path of the raw file.
    """
    target = cfg.source_file
    if os.path.isfile(target) and not force_download:
        log.info("Raw file already present, skipping download: %s", target)
        return target

    url = cfg.section("source")["url"]
    log.info("Downloading %s", url)
    os.makedirs(cfg.source_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        local_path = os.path.join(tmp, os.path.basename(target))
        try:
            with (
                urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as resp,
                open(local_path, "wb") as out,
            ):
                shutil.copyfileobj(resp, out)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise IngestionError(
                f"Could not download {url} ({exc}). If the cluster has no internet access, "
                "upload the file manually as described in data/README.md."
            ) from exc

        if os.path.getsize(local_path) == 0:
            raise IngestionError(f"Downloaded file from {url} is empty")

        shutil.copyfile(local_path, target)

    log.info("Raw file landed at %s (sha256=%s)", target, _sha256(target)[:16])
    return target


def read_header(path: str) -> list[str]:
    """Read only the first line of the CSV and split it into column names."""
    with open(path, encoding="utf-8") as fh:
        first_line = fh.readline()
    if not first_line:
        raise IngestionError(f"{path} is empty")
    return first_line.rstrip("\r\n").split(",")


def read_raw_csv(spark: SparkSession, path: str) -> DataFrame:
    """Read the CSV as all-string columns, capturing malformed lines.

    PERMISSIVE mode + a corrupt-record column means a broken line is kept and
    flagged rather than crashing the read (FAILFAST) or vanishing silently
    (DROPMALFORMED). Notebook 03 counts these lines and leaves them out of Silver.
    """
    return (
        spark.read.format("csv")
        .schema(bronze_read_schema())
        .option("header", "true")
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", CORRUPT_RECORD_COL)
        .load(path)
    )


def add_ingestion_metadata(df: DataFrame) -> DataFrame:
    """Add two lineage columns: when the row was loaded, and from which file.

    `_metadata` is a hidden column Spark exposes on every file-based read;
    `file_path` inside it is the exact file each row came from.
    """
    return df.select(
        "*",
        F.current_timestamp().alias("_ingested_at"),
        F.col("_metadata.file_path").alias("_source_file"),
    )
