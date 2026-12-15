"""Consistent logging for notebooks and jobs.

Databricks notebooks re-run cells often, which normally stacks duplicate
handlers and prints every message several times. get_logger() is idempotent:
it attaches exactly one handler per logger no matter how often it is called.
"""

from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_ROOT = "churn"


def get_logger(name: str = _ROOT, level: str = "INFO") -> logging.Logger:
    """Return a logger under the 'churn' namespace with a single stdout handler.

    Args:
        name: Logger name, usually the module or notebook name.
        level: Log level name, e.g. "INFO" or "DEBUG".
    """
    full_name = name if name.startswith(_ROOT) else f"{_ROOT}.{name}"

    root = logging.getLogger(_ROOT)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(handler)
        # Stop messages also flowing to the Databricks/py4j root logger.
        root.propagate = False
    root.setLevel(level.upper())

    return logging.getLogger(full_name)
