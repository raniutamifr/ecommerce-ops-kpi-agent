"""Figures for the README: weekly KPI trends with detected anomalies, and the root-cause ranking of incident 1."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opsagent import kpis  # noqa: E402

fig, axes = plt.subplots(1, 4, figsize=(16, 3.2))
for ax, (k, meta) in zip(axes, kpis.KPIS.items()):
    t = kpis.kpi_trend(k); t["period"] = pd.to_datetime(t.period)
    a = kpis.detect_anomalies(k); a["period"] = pd.to_datetime(a.period)
    ax.plot(t.period, 100 * t.value, color="#1f4e79", lw=1.8)
    ax.scatter(a.period, 100 * a.value, color="#d62728", zorder=3, label="anomaly")
    ax.set_title(meta["label"], fontsize=10); ax.set_ylabel("%"); ax.grid(alpha=.3)
    ax.tick_params(axis="x", labelrotation=45, labelsize=8)
axes[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(ROOT / "docs" / "kpi_trends.png", dpi=150)

rc = kpis.root_cause("late_delivery_rate", "2026-09-14", "2026-09-27", top_n=6)
lab = [", ".join(f"{k}={v}" for k, v in s["segment"].items()) for s in rc["top_segments"]][::-1]
val = [s["contribution_pp"] for s in rc["top_segments"]][::-1]
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.barh(lab, val, color="#1f4e79"); ax.axvline(rc["change_pp"], color="#d62728", ls="--", label=f"total change {rc['change_pp']:+.2f} pp")
ax.set_xlabel("contribution to the change (pp)"); ax.set_title("Late-delivery rate, 14-27 Sep vs previous 4 weeks", fontsize=10)
ax.legend(fontsize=8, loc="lower right"); fig.tight_layout(); fig.savefig(ROOT / "docs" / "root_cause_inc1.png", dpi=150)
print("figures written")
