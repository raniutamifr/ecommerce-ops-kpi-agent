"""The KPI engine must recover the three injected incidents, and the SQL guard must block writes."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "data"))

from generate_data import INCIDENTS  # noqa: E402
from opsagent import db, kpis  # noqa: E402


@pytest.mark.parametrize("inc", INCIDENTS, ids=[i["id"] for i in INCIDENTS])
def test_root_cause_finds_driver(inc):
    rc = kpis.root_cause(inc["kpi"], inc["start"], min(inc["end"], "2026-10-25"))
    top = rc["top_segments"][0]["segment"]
    truth = {k: v for k, v in inc["segment"].items() if k in kpis.DIMENSIONS}
    assert any(top.get(k) == v for k, v in truth.items()), (top, truth)
    assert rc["change_pp"] > 0


@pytest.mark.parametrize("inc", INCIDENTS, ids=[i["id"] for i in INCIDENTS])
def test_anomaly_detected_in_incident_week(inc):
    import pandas as pd
    weeks = pd.to_datetime(kpis.detect_anomalies(inc["kpi"]).period)
    s, e = pd.Timestamp(inc["start"]), pd.Timestamp(inc["end"])
    assert any(w <= e and w + pd.Timedelta(days=6) >= s for w in weeks)


@pytest.mark.parametrize("sql", ["DELETE FROM orders", "SELECT 1; DROP TABLE orders", "PRAGMA table_info(orders)",
                                 "UPDATE orders SET gmv = 0"])
def test_sql_guard_blocks_writes(sql):
    with pytest.raises(ValueError):
        db.safe_sql(sql)


def test_sql_guard_allows_select():
    df = db.safe_sql("SELECT carrier, COUNT(*) AS n FROM orders GROUP BY carrier")
    assert set(df.carrier) == {"SwiftShip", "XpressLog", "BlueRoute"}


def test_grounding_check_reads_decimal_commas():
    """Indonesian answers write 12,49%; the check must not read that as 49% (eval run 2, Q2)."""
    import importlib.util
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    steps = [SimpleNamespace(result={"rate": 0.1249, "baseline": 0.0803})]
    assert ev.grounded("naik menjadi 12,49% dari 8,03%", steps) == (True, [])
    assert ev.grounded("rose to 12.49% from 8.03%", steps) == (True, [])
    assert ev.grounded("naik menjadi 15,70%", steps)[0] is False
