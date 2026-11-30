"""Tools the agent can call. Each tool has a JSON schema (for the LLM) and returns JSON-serialisable data."""
from __future__ import annotations

import json
from typing import Any

from . import db, kpis

KPI_ENUM = list(kpis.KPIS)


def list_kpis() -> dict:
    return {k: v["help"] for k, v in kpis.KPIS.items()}


def describe_tables() -> dict:
    return db.schema()


def get_kpi_trend(kpi: str, grain: str = "week", filters: dict | None = None) -> list[dict]:
    t = kpis.kpi_trend(kpi, grain, filters)
    t["value"] = t.value.round(4)
    return t.to_dict("records")


def find_anomalies(kpi: str | None = None) -> list[dict]:
    out = []
    for k in [kpi] if kpi else KPI_ENUM:
        a = kpis.detect_anomalies(k)
        for r in a.itertuples():
            out.append({"kpi": k, "week_start": r.period, "value": round(r.value, 4),
                        "baseline": round(r.baseline, 4), "z_score": round(r.z, 1)})
    return sorted(out, key=lambda r: -r["z_score"])


def explain_change(kpi: str, start: str, end: str, baseline_days: int = 28) -> dict:
    return kpis.root_cause(kpi, start, end, baseline_days)


def run_sql(query: str) -> dict:
    df = db.safe_sql(query)
    truncated = len(df) > db.MAX_ROWS
    return {"columns": list(df.columns), "rows": df.head(db.MAX_ROWS).values.tolist(), "truncated": truncated}


TOOLS: dict[str, dict[str, Any]] = {
    "list_kpis": {"fn": list_kpis, "description": "List the available KPIs and their definitions.",
                  "parameters": {"type": "object", "properties": {}}},
    "describe_tables": {"fn": describe_tables, "description": "Return the tables and columns of the operations database.",
                        "parameters": {"type": "object", "properties": {}}},
    "get_kpi_trend": {
        "fn": get_kpi_trend,
        "description": "Weekly (or daily) values of one KPI, optionally filtered, e.g. filters={'carrier': 'XpressLog'}.",
        "parameters": {"type": "object", "properties": {
            "kpi": {"type": "string", "enum": KPI_ENUM},
            "grain": {"type": "string", "enum": ["week", "day"]},
            "filters": {"type": "object", "description": "optional segment filter",
                        "properties": {d: {"type": "string"} for d in kpis.DIMENSIONS}}},
            "required": ["kpi"]}},
    "find_anomalies": {
        "fn": find_anomalies,
        "description": "Find weeks in which a KPI rose significantly above its recent baseline. Omit kpi to scan all KPIs.",
        "parameters": {"type": "object", "properties": {"kpi": {"type": "string", "enum": KPI_ENUM}}}},
    "explain_change": {
        "fn": explain_change,
        "description": ("Root-cause analysis: compare a KPI in the window [start, end] (YYYY-MM-DD) with the preceding "
                        "baseline and rank the segments (carrier, warehouse, seller, payment method, ...) that drive the change."),
        "parameters": {"type": "object", "properties": {
            "kpi": {"type": "string", "enum": KPI_ENUM}, "start": {"type": "string"}, "end": {"type": "string"},
            "baseline_days": {"type": "integer"}}, "required": ["kpi", "start", "end"]}},
    "run_sql": {
        "fn": run_sql,
        "description": "Run one read-only SQLite SELECT query on the operations database (max 200 rows).",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
}


def call(name: str, args: dict) -> Any:
    """Execute a tool; errors are returned to the model as data so it can correct itself."""
    if name not in TOOLS:
        return {"error": f"unknown tool {name}"}
    try:
        return TOOLS[name]["fn"](**(args or {}))
    except Exception as e:  # noqa: BLE001 - the model should see the error message
        return {"error": f"{type(e).__name__}: {e}"}


def short(result: Any, n: int = 300) -> str:
    s = json.dumps(result, default=str)
    return s if len(s) <= n else s[:n] + " ..."
