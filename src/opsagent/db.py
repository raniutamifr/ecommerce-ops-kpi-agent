"""Read-only access to the operations database, with a guard for LLM-written SQL."""
from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path

import pandas as pd

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "ops.db"
MAX_ROWS = 200
_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum)\b", re.I)


def db_path(path: str | None = None) -> str:
    p = Path(path or os.getenv("OPS_DB", DEFAULT_DB))
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run: python data/generate_data.py")
    return str(p)


def connect(path: str | None = None) -> sqlite3.Connection:
    """SQLite connection opened in read-only mode."""
    return sqlite3.connect(f"file:{db_path(path)}?mode=ro", uri=True)


def schema(path: str | None = None) -> dict[str, list[str]]:
    with connect(path) as con:
        tabs = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: [f"{c[1]} ({c[2]})" for c in con.execute(f"PRAGMA table_info({t})")] for t in tabs}


def safe_sql(sql: str, path: str | None = None) -> pd.DataFrame:
    """Run one SELECT statement. Rejects anything that could modify data; caps the result size."""
    s = sql.strip().rstrip(";")
    if ";" in s:
        raise ValueError("only one statement is allowed")
    if not re.match(r"^\s*(with|select)\b", s, re.I) or _FORBIDDEN.search(s):
        raise ValueError("only read-only SELECT queries are allowed")
    with connect(path) as con:
        df = pd.read_sql(f"SELECT * FROM ({s}) LIMIT {MAX_ROWS + 1}", con)
    return df
