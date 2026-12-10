from __future__ import annotations

import os
import sys

import pytest


def pytest_collection_modifyitems(config, items):
    """Local Spark on Windows needs Hadoop's winutils and otherwise hangs instead of
    failing. The ETL runs in Docker anyway, so test it there (`make test-etl`)."""
    if sys.platform != "win32" or os.environ.get("HADOOP_HOME"):
        return
    skip = pytest.mark.skip(reason="Spark on Windows without HADOOP_HOME: run `make test-etl`")
    for item in items:
        if "spark" in item.keywords:
            item.add_marker(skip)
