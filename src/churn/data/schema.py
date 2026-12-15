"""The raw data contract for the IBM Telco Customer Churn CSV.

Bronze keeps every column as a string. Typing happens in Silver, where we can
decide deliberately what to do with bad values (for example the blank
TotalCharges of brand-new customers) instead of letting a reader silently turn
them into nulls.
"""

from __future__ import annotations

from collections.abc import Sequence

from pyspark.sql.types import StringType, StructField, StructType

# Column order exactly as it appears in the source file header.
RAW_COLUMNS: tuple[str, ...] = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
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
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)

# Spark puts any line it cannot split into the expected columns here,
# instead of failing or silently dropping it.
CORRUPT_RECORD_COL = "_corrupt_record"


class SchemaValidationError(ValueError):
    """Raised when the source file does not match the expected data contract."""


def bronze_read_schema() -> StructType:
    """Explicit all-string read schema plus the corrupt-record capture column."""
    fields = [StructField(name, StringType(), nullable=True) for name in RAW_COLUMNS]
    fields.append(StructField(CORRUPT_RECORD_COL, StringType(), nullable=True))
    return StructType(fields)


def validate_header(actual: Sequence[str], expected: Sequence[str] = RAW_COLUMNS) -> None:
    """Fail fast if the file's header differs from the contract.

    Why: with an explicit schema Spark maps columns by *position*, not name.
    If the publisher ever reorders or renames columns, a positional read would
    quietly put MonthlyCharges values into the tenure column. Checking names
    first turns that silent corruption into a loud, early error.
    """
    actual_clean = [c.strip().lstrip("﻿") for c in actual]
    missing = [c for c in expected if c not in actual_clean]
    unexpected = [c for c in actual_clean if c not in expected]

    problems = []
    if missing:
        problems.append(f"missing columns: {missing}")
    if unexpected:
        problems.append(f"unexpected columns: {unexpected}")
    if not problems and list(actual_clean) != list(expected):
        problems.append(f"column order differs: expected {list(expected)}, got {actual_clean}")

    if problems:
        raise SchemaValidationError("Source header does not match the contract; " + "; ".join(problems))
