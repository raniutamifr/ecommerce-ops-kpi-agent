"""Streamlit front end: KPI monitor, root-cause explorer and chat with the agent.

    streamlit run app/streamlit_app.py
"""
import json
import subprocess
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opsagent import config  # noqa: E402

config.load_env()  # .env overrides empty shell variables

if not (ROOT / "data" / "ops.db").exists():
    subprocess.run([sys.executable, str(ROOT / "data" / "generate_data.py")], check=True)

from opsagent import kpis, tools  # noqa: E402
from opsagent.agent import make_agent  # noqa: E402

st.set_page_config(page_title="Ops KPI Agent", layout="wide")
st.title("Ops KPI Agent")
st.caption("Monitor e-commerce operations KPIs, find anomalies and explain them with an LLM agent. Synthetic data.")

with st.sidebar:
    default = "gemini" if config.gemini_key() else "mock"
    provider = st.radio("LLM provider", ["gemini", "mock"], index=["gemini", "mock"].index(default),
                        help="mock = deterministic planner that uses the same tools, no API key needed")
    if provider == "gemini" and not config.gemini_key():
        st.warning("GEMINI_API_KEY is not set. Run scripts/set_gemini_key.sh or use mock.")

tab_mon, tab_rca, tab_chat = st.tabs(["KPI monitor", "Root-cause explorer", "Ask the agent"])

with tab_mon:
    summ = kpis.kpi_summary()
    cols = st.columns(len(summ))
    for c, r in zip(cols, summ.itertuples()):
        c.metric(r.label, f"{r.value:.2%}", f"{r.delta_pp:+.2f} pp vs 4-week avg", delta_color="inverse")
    st.caption(f"Last full week starting {summ.week.iloc[0]}")
    for k, meta in kpis.KPIS.items():
        t = kpis.kpi_trend(k)
        a = kpis.detect_anomalies(k)
        t["anomaly"] = t.period.isin(a.period)
        base = alt.Chart(t).encode(x=alt.X("period:T", title="week"), y=alt.Y("value:Q", title=meta["label"], axis=alt.Axis(format="%")))
        chart = base.mark_line(point=False) + base.transform_filter("datum.anomaly").mark_point(color="red", size=90, filled=True)
        st.altair_chart(chart.properties(height=180, title=f"{meta['label']} - {meta['help']}"), width="stretch")

with tab_rca:
    c1, c2, c3 = st.columns(3)
    kpi = c1.selectbox("KPI", list(kpis.KPIS), format_func=lambda k: kpis.KPIS[k]["label"])
    start = c2.date_input("Window start", pd.Timestamp("2026-09-14"))
    end = c3.date_input("Window end", pd.Timestamp("2026-09-27"))
    if st.button("Explain change"):
        rc = kpis.root_cause(kpi, str(start), str(end))
        st.write(f"**{kpis.KPIS[kpi]['label']}**: {rc['rate_baseline']:.2%} (baseline {rc['baseline_window'][0]} to "
                 f"{rc['baseline_window'][1]}) -> {rc['rate_incident']:.2%}  (**{rc['change_pp']:+.2f} pp**)")
        df = pd.DataFrame([{**{"segment": ", ".join(f"{k}={v}" for k, v in s["segment"].items())},
                            **{k: v for k, v in s.items() if k != "segment"}} for s in rc["top_segments"]])
        st.dataframe(df, width="stretch", hide_index=True)
        for k, v in rc.items():
            if k.startswith("change_by_"):
                st.bar_chart(pd.Series(v, name="pp of orders"))

with tab_chat:
    examples = ["Why did late deliveries go up in September?", "Kenapa refund naik bulan Oktober?",
                "為什麼付款失敗的客服單暴增？", "Which sellers had the most refunds in October? Show the top 5."]
    q = st.selectbox("Example questions", [""] + examples)
    question = st.text_input("Your question", value=q)
    if st.button("Ask") and question:
        with st.spinner("Agent is working..."):
            try:
                r = make_agent(provider).run(question)
            except Exception as e:  # noqa: BLE001
                st.error(str(e)); st.stop()
        st.markdown(r.answer)
        with st.expander(f"Agent trace: {len(r.steps)} tool calls, {r.input_tokens} + {r.output_tokens} tokens ({r.provider}/{r.model})"):
            for i, s in enumerate(r.steps, 1):
                st.markdown(f"**{i}. `{s.tool}`** `{json.dumps(s.args, default=str)}`")
                st.code(tools.short(s.result, 1500), language="json")
