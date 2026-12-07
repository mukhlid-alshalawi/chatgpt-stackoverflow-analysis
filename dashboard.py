import pandas as pd
import streamlit as st

st.title("Stack Overflow Before and After ChatGPT")

monthly = pd.read_csv("monthly.csv", parse_dates=["Month"])

tag = st.selectbox("Choose a language", sorted(monthly["Tag"].unique()))
data = monthly[monthly["Tag"] == tag]

st.line_chart(data, x="Month", y="Questions")
pivot = monthly.pivot(index="Month", columns="Tag", values="Questions")
before = pivot.loc["2021-12-01":"2022-11-01", tag].mean()
after = pivot.loc["2025-11-01":"2026-10-01", tag].mean()

col1, col2, col3 = st.columns(3)
col1.metric("Before ChatGPT (monthly)", f"{before:,.0f}")
col2.metric("Last 12 months (monthly)", f"{after:,.0f}")
col3.metric("Change", f"{(after - before) / before * 100:.1f}%")
st.subheader("Change by language (%)")
all_before = pivot.loc["2021-12-01":"2022-11-01"].mean()
all_after = pivot.loc["2025-11-01":"2026-10-01"].mean()
change = ((all_after - all_before) / all_before * 100).drop("ALL")
st.bar_chart(change)

st.subheader("Notes")
st.write("The decline started before ChatGPT and then accelerated. "
         "Timing alone does not prove causation.")