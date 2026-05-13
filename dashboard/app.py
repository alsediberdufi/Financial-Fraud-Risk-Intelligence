from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"


st.set_page_config(page_title="Financial Fraud Risk Intelligence", layout="wide")
st.title("Financial Fraud Risk Intelligence")


@st.cache_data
def load_data():
    transactions = pd.read_csv(DATA_DIR / "transactions.csv", parse_dates=["transaction_time"])
    scored = pd.read_csv(DATA_DIR / "scored_transactions.csv", parse_dates=["transaction_time"])
    thresholds = pd.read_csv(REPORT_DIR / "threshold_cost_analysis.csv")
    return transactions, scored, thresholds


tx, scored, thresholds = load_data()

fraud_value = tx.loc[tx["is_fraud"] == 1, "amount"].sum()
alerts = int(scored["predicted_alert"].sum())
false_positives = int((scored["alert_outcome"] == "false_positive").sum())
fraud_capture_rate = (scored["alert_outcome"] == "true_positive").sum() / max((scored["is_fraud"] == 1).sum(), 1)

st.subheader("Portfolio KPIs")
metric_cols = st.columns(5)
metric_cols[0].metric("Transactions", f"{len(tx):,}")
metric_cols[1].metric("Confirmed fraud rate", f"{tx['is_fraud'].mean():.2%}")
metric_cols[2].metric("Confirmed fraud value", f"${fraud_value:,.0f}")
metric_cols[3].metric("Model alerts", f"{alerts:,}")
metric_cols[4].metric("Fraud capture rate", f"{fraud_capture_rate:.2%}")
st.caption(
    "These KPIs summarize the scale of the transaction population, the confirmed fraud exposure, "
    "and how many transactions the model sends to manual review."
)

left, right = st.columns([1.1, 0.9])
with left:
    daily = (
        tx.assign(date=tx["transaction_time"].dt.date)
        .groupby("date")
        .agg(transactions=("transaction_id", "count"), fraud_rate=("is_fraud", "mean"))
        .reset_index()
    )
    st.plotly_chart(
        px.line(daily, x="date", y="fraud_rate", title="Daily Fraud Rate", markers=False),
        use_container_width=True,
    )
    st.caption(
        "This chart monitors fraud rate over time. Spikes can indicate campaign-style fraud, "
        "seasonality, or changes in transaction behavior that need investigation."
    )

with right:
    category = (
        tx.groupby("category")
        .agg(transactions=("transaction_id", "count"), fraud_rate=("is_fraud", "mean"))
        .reset_index()
        .sort_values("fraud_rate", ascending=False)
    )
    st.plotly_chart(
        px.bar(category, x="category", y="fraud_rate", title="Fraud Rate by Category"),
        use_container_width=True,
    )
    st.caption(
        "This chart shows which transaction categories carry the highest fraud risk. It helps focus "
        "rule tuning and analyst review on the riskiest parts of the portfolio."
    )

left, right = st.columns(2)
with left:
    st.plotly_chart(
        px.histogram(scored, x="risk_score", color="is_fraud", nbins=40, title="Risk Score Distribution"),
        use_container_width=True,
    )
    st.caption(
        "This chart compares model risk scores for fraudulent and legitimate transactions. A useful "
        "model should push more confirmed fraud cases toward higher scores."
    )

with right:
    st.plotly_chart(
        px.line(thresholds, x="threshold", y="total_cost", title="Business Cost by Risk Threshold"),
        use_container_width=True,
    )
    st.caption(
        "This chart selects the operating threshold using business cost, not accuracy alone. The lowest "
        "point balances missed fraud, review effort, and false positive cost."
    )

st.subheader("Alert Quality")
outcomes = scored["alert_outcome"].value_counts().rename_axis("outcome").reset_index(name="transactions")
st.plotly_chart(px.bar(outcomes, x="outcome", y="transactions"), use_container_width=True)
st.caption(
    "This chart breaks model decisions into true positives, false positives, missed fraud, and cleared "
    "transactions. It shows whether the alert queue is useful or too noisy."
)

st.subheader("High-Risk Alert Queue")
alert_queue = scored.loc[scored["predicted_alert"] == 1].sort_values(["risk_score", "amount"], ascending=False)
st.dataframe(
    alert_queue[
        [
            "transaction_id",
            "transaction_time",
            "customer_id",
            "merchant_id",
            "category",
            "region",
            "channel",
            "amount",
            "risk_score",
            "alert_outcome",
        ]
    ].head(250),
    use_container_width=True,
)
st.caption(
    f"This table is the analyst review queue sorted by risk score and amount. "
    f"The test queue contains {false_positives:,} false positives, which should be monitored weekly."
)