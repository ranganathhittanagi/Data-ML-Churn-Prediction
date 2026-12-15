"""Load and query the project configuration (config/config.yaml).

Keeping every table name, path and tunable in one YAML file means notebooks
contain logic only, and moving the project to another catalog is a one-line
change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# src/churn/utils/config.py -> project root is three levels above src/churn/utils
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
# Optional, git-ignored file with your own values (e.g. another catalog); overrides config.yaml key by key.
LOCAL_CONFIG_NAME = "config.local.yaml"

_REQUIRED_SECTIONS = ("project", "unity_catalog", "tables", "source")


class ConfigError(ValueError):
    """Raised when the configuration file is missing or malformed."""


@dataclass(frozen=True)
class ChurnConfig:
    """Typed accessor around the raw YAML dictionary."""

    raw: dict[str, Any]

    # ---- simple settings -------------------------------------------------
    @property
    def seed(self) -> int:
        return int(self.raw["project"]["random_seed"])

    @property
    def log_level(self) -> str:
        return str(self.raw["project"].get("log_level", "INFO"))

    @property
    def catalog(self) -> str:
        return self.raw["unity_catalog"]["catalog"]

    def section(self, name: str) -> dict[str, Any]:
        """Return a top-level config section, failing loudly if it is absent."""
        try:
            return self.raw[name]
        except KeyError as exc:
            raise ConfigError(f"Config section '{name}' is missing") from exc

    # ---- Unity Catalog names --------------------------------------------
    def schema(self, layer: str) -> str:
        """Fully qualified schema for a medallion layer, e.g. 'catalog.silver'."""
        schemas = self.raw["unity_catalog"]["schemas"]
        if layer not in schemas:
            raise ConfigError(f"Unknown layer '{layer}'. Expected one of {sorted(schemas)}")
        return f"{self.catalog}.{schemas[layer]}"

    def table(self, key: str) -> str:
        """Fully qualified table name for a key under `tables:`.

        Example: cfg.table("bronze_customers") -> "workspace.bronze.telco_customers_raw"
        """
        tables = self.raw["tables"]
        if key not in tables:
            raise ConfigError(f"Unknown table key '{key}'. Expected one of {sorted(tables)}")
        entry = tables[key]
        return f"{self.schema(entry['layer'])}.{entry['name']}"

    # ---- raw file location ----------------------------------------------
    @property
    def volume_root(self) -> str:
        """Root of the Unity Catalog Volume for raw data, e.g. /Volumes/workspace/bronze/raw_data."""
        vol = self.raw["source"]["volume"]
        schema_name = self.raw["unity_catalog"]["schemas"][vol["schema"]]
        return f"/Volumes/{self.catalog}/{schema_name}/{vol['name']}"

    @property
    def source_dir(self) -> str:
        """Volume folder where the raw CSV lands."""
        return f"{self.volume_root}/{self.raw['source']['volume']['subdir']}"

    @property
    def source_file(self) -> str:
        """Full Volume path of the raw CSV."""
        return f"{self.source_dir}/{self.raw['source']['file_name']}"

    @property
    def spark_ml_tmp_dir(self) -> str:
        """Volume folder for Spark ML's temporary files on serverless compute (see churn.models.trainer)."""
        return f"{self.volume_root}/{self.raw['mlflow']['spark_ml_tmp_subdir']}"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return `base` with `override` applied: nested mappings merge, every other value is replaced."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse {path}: {exc}") from exc


def load_config(path: str | Path | None = None) -> ChurnConfig:
    """Read config.yaml, apply config.local.yaml next to it if present, and check the required sections.

    Args:
        path: Optional override; defaults to <project root>/config/config.yaml.

    Raises:
        ConfigError: if the file is missing, unparsable or incomplete.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    raw = _read_yaml(config_path)
    if not isinstance(raw, dict):
        raise ConfigError(f"{config_path} must contain a YAML mapping")

    local_path = config_path.with_name(LOCAL_CONFIG_NAME)
    if local_path.is_file():
        local = _read_yaml(local_path) or {}
        if not isinstance(local, dict):
            raise ConfigError(f"{local_path} must contain a YAML mapping")
        raw = _deep_merge(raw, local)

    missing = [s for s in _REQUIRED_SECTIONS if s not in raw]
    if missing:
        raise ConfigError(f"{config_path} is missing sections: {missing}")

    return ChurnConfig(raw=raw)
