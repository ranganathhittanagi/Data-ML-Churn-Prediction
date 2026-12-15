# Tests

Unit tests are not part of this project yet.

When they are added, the plan is:

- Pure-Python logic, such as config loading and risk banding, tested with `pytest` locally.
- Spark logic, such as schema validation, feature engineering and the split, tested against small in-memory DataFrames. This needs Java locally or Databricks Connect.
