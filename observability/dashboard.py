"""
Streamlit observability dashboard for the RAG platform.

Reads the SQLite query log and renders:
    - latency over time (retrieval vs generation, stacked)
    - cumulative token cost over time
    - per-query hit-rate
    - a table of recent queries with expandable retrieved-chunk detail
    - a date-range filter (log grows unbounded over time otherwise)

Run:
    streamlit run observability/dashboard.py
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from observability.logger import fetch_logs  # noqa: E402

st.set_page_config(page_title="RAG Observability Dashboard", layout="wide")

st.title("RAG Query Observability Dashboard")
st.caption(
    "Reads query telemetry logged by observability/logger.py every time "
    "rag.answer_question() is called. Run demo.py first to populate data."
)

# --------------------------------------------------------------------------
# Load + date-range filter
# --------------------------------------------------------------------------
raw_logs = fetch_logs()

if not raw_logs:
    st.warning(
        "No query logs found yet. Run `python demo.py` to generate some "
        "traffic against the RAG pipeline, then refresh this page."
    )
    st.stop()

df = pd.DataFrame(raw_logs)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp")

min_date = df["timestamp"].min().date()
max_date = df["timestamp"].max().date()

st.sidebar.header("Filters")
date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = end_date = date_range

mask = (df["timestamp"].dt.date >= start_date) & (df["timestamp"].dt.date <= end_date)
filtered = df.loc[mask].copy()

if filtered.empty:
    st.info("No queries in the selected date range.")
    st.stop()

# --------------------------------------------------------------------------
# Summary metrics
# --------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total queries", len(filtered))
col2.metric("Avg total latency (s)", f"{filtered['total_latency_seconds'].mean():.3f}")
col3.metric("Hit rate", f"{filtered['hit_rate'].mean() * 100:.1f}%")
col4.metric("Cumulative cost (USD)", f"${filtered['estimated_cost_usd'].sum():.4f}")

mode_counts = filtered["mode"].value_counts()
st.caption(f"Query modes in range: {dict(mode_counts)}")

# --------------------------------------------------------------------------
# Latency over time (retrieval vs generation)
# --------------------------------------------------------------------------
st.subheader("Latency over time (retrieval vs. generation)")
latency_df = filtered.set_index("timestamp")[
    ["retrieval_latency_seconds", "generation_latency_seconds"]
].rename(columns={
    "retrieval_latency_seconds": "Retrieval latency (s)",
    "generation_latency_seconds": "Generation latency (s)",
})
st.line_chart(latency_df)

# --------------------------------------------------------------------------
# Cumulative token cost
# --------------------------------------------------------------------------
st.subheader("Cumulative estimated cost over time")
cost_df = filtered.set_index("timestamp")[["estimated_cost_usd"]].copy()
cost_df["cumulative_cost_usd"] = cost_df["estimated_cost_usd"].cumsum()
st.line_chart(cost_df[["cumulative_cost_usd"]].rename(
    columns={"cumulative_cost_usd": "Cumulative cost (USD)"}
))

# --------------------------------------------------------------------------
# Per-query hit-rate
# --------------------------------------------------------------------------
st.subheader("Per-query retrieval hit-rate")
hit_df = filtered.set_index("timestamp")[["hit_rate"]].rename(
    columns={"hit_rate": "Hit rate (1 = retrieved >=1 chunk)"}
)
st.bar_chart(hit_df)

# --------------------------------------------------------------------------
# Recent queries table with expandable chunk detail
# --------------------------------------------------------------------------
st.subheader("Recent queries")
recent = filtered.sort_values("timestamp", ascending=False).head(50)

for _, row in recent.iterrows():
    header = (
        f"{row['timestamp']:%Y-%m-%d %H:%M:%S} | mode={row['mode']} | "
        f"total_latency={row['total_latency_seconds']:.3f}s | "
        f"cost=${row['estimated_cost_usd']:.5f} | hit_rate={row['hit_rate']:.0f}"
    )
    with st.expander(header):
        st.markdown(f"**Question:** {row['question']}")
        st.markdown(f"**Answer:**\n\n{row['answer']}")
        try:
            sources = json.loads(row["sources_json"])
        except (TypeError, json.JSONDecodeError):
            sources = []
        if sources:
            st.markdown("**Retrieved chunks:**")
            st.dataframe(pd.DataFrame(sources), use_container_width=True)
        else:
            st.markdown("_No chunks retrieved._")
