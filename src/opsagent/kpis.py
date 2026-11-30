"""KPI definitions, trends, anomaly detection and root-cause (contribution) analysis.

All KPIs are ratios  numerator / denominator  over orders, so a change between two periods
can be decomposed exactly into contributions of segments (carrier, warehouse, seller, ...).
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd

from .db import connect

DIMENSIONS = ["region", "warehouse", "carrier", "category", "payment_method", "seller_id"]

KPIS = {
    "late_delivery_rate": {"label": "Late-delivery rate", "num": "is_late",
                           "help": "share of orders delivered after the promised date"},
    "refund_rate": {"label": "Refund rate", "num": "has_refund",
                    "help": "share of orders with a return/refund", "breakdown": "refund_reason"},
    "ticket_rate": {"label": "CS ticket rate", "num": "has_ticket",
                    "help": "share of orders with at least one customer-service ticket", "breakdown": "ticket_topic"},
    "payment_ticket_rate": {"label": "Payment-failure ticket rate", "num": "has_payment_ticket",
                            "help": "share of orders with a 'payment_failed' ticket"},
}

_ORDER_SQL = """
SELECT o.order_id, o.order_date, o.region, o.warehouse, o.carrier, o.category, o.payment_method, o.seller_id, o.gmv,
       s.is_late, s.delivered_days, s.promised_days,
       CASE WHEN r.order_id IS NULL THEN 0 ELSE 1 END AS has_refund, r.reason AS refund_reason,
       CASE WHEN t.order_id IS NULL THEN 0 ELSE 1 END AS has_ticket, t.topic AS ticket_topic,
       CASE WHEN t.topic = 'payment_failed' THEN 1 ELSE 0 END AS has_payment_ticket,
       t.first_response_hours
FROM orders o
JOIN shipments s ON s.order_id = o.order_id
LEFT JOIN returns r ON r.order_id = o.order_id
LEFT JOIN tickets t ON t.order_id = o.order_id
"""


@lru_cache(maxsize=4)
def order_frame(db_path: str | None = None) -> pd.DataFrame:
    with connect(db_path) as con:
        df = pd.read_sql(_ORDER_SQL, con)
    df["order_date"] = pd.to_datetime(df.order_date)
    df["week"] = df.order_date.dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")
    return df


def _check_kpi(kpi: str):
    if kpi not in KPIS:
        raise ValueError(f"unknown KPI '{kpi}'. Available: {', '.join(KPIS)}")


def _filter(df: pd.DataFrame, filters: dict | None) -> pd.DataFrame:
    for k, v in (filters or {}).items():
        if k not in df.columns:
            raise ValueError(f"unknown filter column '{k}'")
        df = df[df[k].isin(v if isinstance(v, list) else [v])]
    return df


def kpi_trend(kpi: str, grain: str = "week", filters: dict | None = None, db_path: str | None = None) -> pd.DataFrame:
    """Value of a KPI per week (grain='week') or per day (grain='day')."""
    _check_kpi(kpi)
    df = _filter(order_frame(db_path), filters)
    key = "week" if grain == "week" else df.order_date.dt.strftime("%Y-%m-%d")
    g = df.groupby(key).agg(numerator=(KPIS[kpi]["num"], "sum"), denominator=("order_id", "count"))
    g["value"] = g.numerator / g.denominator
    g.index.name = "period"
    return g.reset_index()


def detect_anomalies(kpi: str, grain: str = "week", window: int = 4, z: float = 3.0, db_path: str | None = None) -> pd.DataFrame:
    """Periods where the KPI rises above the median of the previous `window` periods by more than `z` binomial SEs.

    The median keeps one bad period from inflating the baseline of the following ones.
    Only increases are flagged, because all KPIs here are "lower is better".
    """
    t = kpi_trend(kpi, grain, db_path=db_path)
    base = t.value.shift(1).rolling(window).median()
    se = np.sqrt(base * (1 - base) / t.denominator)
    t["baseline"] = base
    t["z"] = (t.value - base) / se
    t["is_anomaly"] = t.z > z
    return t[t.is_anomaly].reset_index(drop=True)


def root_cause(kpi: str, start: str, end: str, baseline_days: int = 28, dimensions: list[str] | None = None,
               top_n: int = 5, db_path: str | None = None) -> dict:
    """Explain the change of a ratio KPI between a baseline window and the incident window [start, end].

    For every segment s of a dimension:  contribution_s = share_s(incident) * (rate_s(incident) - rate_s(baseline)).
    The contributions of one dimension sum to the rate change minus a mix term, so the largest contributions
    point to the segments that drive the change. Pairs of dimensions are also checked.
    """
    _check_kpi(kpi)
    num = KPIS[kpi]["num"]
    df = order_frame(db_path)
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    b0 = s - pd.Timedelta(days=baseline_days)
    inc = df[(df.order_date >= s) & (df.order_date <= e)]
    base = df[(df.order_date >= b0) & (df.order_date < s)]
    if inc.empty or base.empty:
        raise ValueError("no data in the incident or baseline window")
    r_i, r_b = inc[num].mean(), base[num].mean()
    dims = dimensions or DIMENSIONS
    rows = []
    groups = [[d] for d in dims] + [list(p) for p in combinations(dims, 2)]
    for g in groups:
        a = inc.groupby(g).agg(n_i=(num, "size"), k_i=(num, "sum"))
        b = base.groupby(g).agg(n_b=(num, "size"), k_b=(num, "sum"))
        m = a.join(b, how="left").fillna(0)
        m = m[(m.n_i >= 30) & (m.n_b >= 30)]
        if m.empty: continue
        m["rate_incident"] = m.k_i / m.n_i
        m["rate_baseline"] = m.k_b / m.n_b
        m["share_incident"] = m.n_i / len(inc)
        m["contribution_pp"] = 100 * m.share_incident * (m.rate_incident - m.rate_baseline)
        for idx, r in m.iterrows():
            idx = idx if isinstance(idx, tuple) else (idx,)
            rows.append({"segment": {k: str(v) for k, v in zip(g, idx)}, "n_orders": int(r.n_i),
                         "rate_baseline": round(float(r.rate_baseline), 4), "rate_incident": round(float(r.rate_incident), 4),
                         "contribution_pp": round(float(r.contribution_pp), 2)})
    change_pp = 100 * (r_i - r_b)
    sign = 1 if change_pp >= 0 else -1
    rows.sort(key=lambda x: -sign * x["contribution_pp"])
    # a two-dimension segment that explains >= 80% of its parent's contribution is more specific: list it first
    for r in rows:
        r["specific"] = False
    for r in rows:
        if len(r["segment"]) == 2 and any(
                len(p["segment"]) == 1 and p["segment"].items() <= r["segment"].items()
                and sign * r["contribution_pp"] >= 0.8 * sign * p["contribution_pp"] > 0 for p in rows):
            r["specific"] = True
    rows.sort(key=lambda x: (-sign * x["contribution_pp"] * (1.25 if x["specific"] else 1.0)))
    top = []
    for r in rows:   # drop segments that are just another name for a segment already listed (same orders)
        if any(t["n_orders"] == r["n_orders"] and t["contribution_pp"] == r["contribution_pp"] for t in top):
            continue
        top.append(r)
        if len(top) == top_n: break
    for r in top: r.pop("specific", None)
    out = {"kpi": kpi, "window": [start, end], "baseline_window": [b0.strftime("%Y-%m-%d"), (s - pd.Timedelta(days=1)).strftime("%Y-%m-%d")],
           "rate_baseline": round(float(r_b), 4), "rate_incident": round(float(r_i), 4), "change_pp": round(float(change_pp), 2),
           "top_segments": top}
    if top:
        best = top[0]
        out["explained_share_by_top_segment"] = round(float(best["contribution_pp"] / change_pp), 2) if change_pp else None
    bd = KPIS[kpi].get("breakdown")
    if bd:  # which reason / topic grew
        ci = inc[inc[num] == 1][bd].value_counts() / len(inc)
        cb = base[base[num] == 1][bd].value_counts() / len(base)
        d = (100 * ci.sub(cb, fill_value=0)).sort_values(ascending=False).round(2)
        out[f"change_by_{bd}_pp"] = {str(k): float(v) for k, v in d.items()}
    return out


def kpi_summary(db_path: str | None = None) -> pd.DataFrame:
    """Last full week vs the four weeks before, for every KPI (used by the dashboard)."""
    rows = []
    for k, meta in KPIS.items():
        t = kpi_trend(k, db_path=db_path)
        last, prev = t.iloc[-1], t.iloc[-5:-1]
        rows.append({"kpi": k, "label": meta["label"], "week": last.period, "value": last.value,
                     "baseline": prev.value.mean(), "delta_pp": 100 * (last.value - prev.value.mean())})
    return pd.DataFrame(rows)
