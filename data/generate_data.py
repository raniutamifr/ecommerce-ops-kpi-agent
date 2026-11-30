"""Generate a synthetic e-commerce operations database (SQLite) with three known incidents.

The data are fully synthetic. Three incidents are injected so that the KPI engine and the
agent can be evaluated against a known ground truth (see INCIDENTS below and eval/questions.json).

    python data/generate_data.py            # writes data/ops.db
"""
import argparse
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

START, END = date(2026, 8, 3), date(2026, 11, 15)          # 15 full weeks, Monday to Sunday
REGIONS = {"North": 0.38, "Central": 0.27, "South": 0.25, "East": 0.10}
WAREHOUSE_OF = {"North": "WH-N1", "Central": "WH-C1", "South": "WH-S1", "East": "WH-C1"}
CARRIERS = {"SwiftShip": 0.45, "XpressLog": 0.35, "BlueRoute": 0.20}
CATEGORIES = {"Electronics": 0.22, "Fashion": 0.28, "Home": 0.20, "Beauty": 0.18, "Groceries": 0.12}
PAYMENTS = {"CreditCard": 0.45, "E-Wallet": 0.35, "COD": 0.20}
TICKET_TOPICS = ["delivery_status", "refund_request", "payment_failed", "item_issue", "account"]

# ground truth, used by the tests and the evaluation set
INCIDENTS = [
    {"id": "INC-1", "kpi": "late_delivery_rate", "start": "2026-09-14", "end": "2026-09-27",
     "segment": {"carrier": "XpressLog", "warehouse": "WH-N1"},
     "description": "Carrier XpressLog lost capacity at warehouse WH-N1: late rate about 8% -> 40%."},
    {"id": "INC-2", "kpi": "refund_rate", "start": "2026-10-05", "end": "2026-11-15",
     "segment": {"seller_id": "S017", "category": "Electronics", "reason": "not_as_described"},
     "description": "Seller S017 (Electronics) listed a wrong product spec: refunds 'not_as_described' surge."},
    {"id": "INC-3", "kpi": "payment_ticket_rate", "start": "2026-10-20", "end": "2026-10-22",
     "segment": {"payment_method": "CreditCard", "topic": "payment_failed"},
     "description": "Card payment gateway outage: 'payment_failed' tickets spike for CreditCard orders."},
]


def pick(rng, d, n):
    keys = list(d)
    p = np.array([d[k] for k in keys], dtype=float)
    return rng.choice(keys, size=n, p=p / p.sum())


def build(seed=7, daily_orders=420):
    rng = np.random.default_rng(seed)
    days = pd.date_range(START, END, freq="D")
    rows = []
    for d in days:
        weekend = d.weekday() >= 5
        n = rng.poisson(daily_orders * (1.15 if weekend else 1.0) * (1 + 0.002 * (d - days[0]).days))
        rows.append(pd.DataFrame({"order_date": d.normalize(), "n": [1] * n}))
    orders = pd.concat(rows, ignore_index=True).drop(columns="n")
    n = len(orders)
    orders.insert(0, "order_id", [f"O{i:06d}" for i in range(1, n + 1)])
    orders["region"] = pick(rng, REGIONS, n)
    orders["warehouse"] = orders.region.map(WAREHOUSE_OF)
    orders["carrier"] = pick(rng, CARRIERS, n)
    orders["category"] = pick(rng, CATEGORIES, n)
    orders["payment_method"] = pick(rng, PAYMENTS, n)
    sellers = np.array([f"S{i:03d}" for i in range(1, 61)])
    w = rng.pareto(1.5, len(sellers)) + 1
    w[16] = 0.0                                   # S017 is set below
    orders["seller_id"] = rng.choice(sellers, n, p=w / w.sum())
    orders.loc[rng.random(n) < 0.06, "seller_id"] = "S017"   # mid-size Electronics seller (about 6% of orders)
    # make S017 a mid-size Electronics seller
    is17 = orders.seller_id == "S017"
    orders.loc[is17, "category"] = "Electronics"
    base_price = {"Electronics": 2200, "Fashion": 650, "Home": 900, "Beauty": 420, "Groceries": 300}
    orders["gmv"] = (orders.category.map(base_price) * rng.lognormal(0, 0.45, n)).round(0)

    # ---- shipments ----
    late_p = np.full(n, 0.07)
    late_p += np.where(orders.carrier == "BlueRoute", 0.03, 0)
    late_p += np.where(orders.region == "East", 0.03, 0)
    d = orders.order_date.dt.date.astype(str)
    inc1 = (d >= INCIDENTS[0]["start"]) & (d <= INCIDENTS[0]["end"]) & (orders.carrier == "XpressLog") & (orders.warehouse == "WH-N1")
    late_p = np.where(inc1, 0.40, late_p)
    is_late = rng.random(n) < late_p
    promised = np.where(orders.region == "East", 4, 3)
    delivered = promised - rng.integers(0, 2, n) + np.where(is_late, rng.integers(1, 5, n), 0)
    shipments = pd.DataFrame({"order_id": orders.order_id, "carrier": orders.carrier, "warehouse": orders.warehouse,
                              "promised_days": promised, "delivered_days": delivered, "is_late": is_late.astype(int)})

    # ---- returns / refunds ----
    ref_p = np.full(n, 0.035) + np.where(orders.category == "Fashion", 0.025, 0)
    ref_p += np.where(is_late, 0.02, 0)
    inc2 = (d >= INCIDENTS[1]["start"]) & (orders.seller_id == "S017")
    ref_p = np.where(inc2, 0.35, ref_p)
    has_ref = rng.random(n) < ref_p
    reasons = np.where(inc2 & (rng.random(n) < 0.85), "not_as_described",
                       rng.choice(["wrong_size", "damaged", "not_as_described", "changed_mind", "late_delivery"],
                                  n, p=[0.30, 0.20, 0.15, 0.20, 0.15]))
    ro = orders[has_ref]
    returns = pd.DataFrame({"order_id": ro.order_id, "reason": reasons[has_ref],
                            "refund_amount": (ro.gmv * rng.uniform(0.8, 1.0, len(ro))).round(0),
                            "created_date": ro.order_date + pd.to_timedelta(rng.integers(3, 10, len(ro)), "D")})

    # ---- customer-service tickets ----
    t_p = np.full(n, 0.06) + np.where(is_late, 0.25, 0) + np.where(has_ref, 0.30, 0)
    inc3 = (d >= INCIDENTS[2]["start"]) & (d <= INCIDENTS[2]["end"]) & (orders.payment_method == "CreditCard")
    t_p = np.where(inc3, 0.55, t_p)
    has_t = rng.random(n) < t_p
    topic = np.where(inc3, "payment_failed",
                     np.where(is_late & (rng.random(n) < 0.7), "delivery_status",
                              np.where(has_ref & (rng.random(n) < 0.7), "refund_request",
                                       rng.choice(TICKET_TOPICS, n, p=[0.30, 0.20, 0.08, 0.27, 0.15]))))
    to = orders[has_t]
    frh = rng.gamma(2.0, 2.0, len(to)) * np.where(inc3[has_t], 3.0, 1.0)   # first response hours
    tickets = pd.DataFrame({"ticket_id": [f"T{i:06d}" for i in range(1, len(to) + 1)], "order_id": to.order_id.values,
                            "created_date": to.order_date.values, "topic": topic[has_t],
                            "first_response_hours": frh.round(1), "resolved": (rng.random(len(to)) < 0.93).astype(int)})
    for df in (orders, returns, tickets):
        for c in df.columns:
            if c.endswith("_date"): df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d")
    return {"orders": orders, "shipments": shipments, "returns": returns, "tickets": tickets}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("ops.db")))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    tabs = build(a.seed)
    Path(a.out).unlink(missing_ok=True)
    with sqlite3.connect(a.out) as con:
        for name, df in tabs.items():
            df.to_sql(name, con, index=False)
        con.execute("CREATE INDEX ix_o ON orders(order_id)"); con.execute("CREATE INDEX ix_s ON shipments(order_id)")
        con.execute("CREATE INDEX ix_r ON returns(order_id)"); con.execute("CREATE INDEX ix_t ON tickets(order_id)")
    print(a.out, {k: len(v) for k, v in tabs.items()})


if __name__ == "__main__":
    main()
