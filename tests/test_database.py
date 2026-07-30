"""
Unit tests for Database layer.
"""

from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy import text

from database.connection import engine


def test_database_connection():
    with engine.connect() as conn:
        result = conn.execute(text("SELECT 1")).scalar()
        assert result == 1


def test_database_table_creation():
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS test_sensor_data;"))
        conn.execute(
            text(
                """
        CREATE TABLE test_sensor_data (
            id INTEGER PRIMARY KEY,
            val FLOAT
        );
        """
            )
        )
        conn.execute(text("INSERT INTO test_sensor_data (id, val) VALUES (1, 123.45);"))

    df = pd.read_sql("SELECT * FROM test_sensor_data WHERE id = 1;", engine)
    assert len(df) == 1
    assert float(df.iloc[0]["val"]) == 123.45
