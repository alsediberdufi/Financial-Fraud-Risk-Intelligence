from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tx = pd.read_csv(DATA_DIR / "transactions.csv", parse_dates=["transaction_time"])

    daily = (
        tx.assign(date=tx["transaction_time"].dt.date)
        .groupby("date")
        .agg(
            transactions=("transaction_id", "count"),
            frauds=("is_fraud", "sum"),
            transaction_value=("amount", "sum"),
            fraud_value=("amount", lambda s: s[tx.loc[s.index, "is_fraud"].eq(1)].sum()),
        )
        .reset_index()
    )
    daily["fraud_rate"] = daily["frauds"] / daily["transactions"]

    category = (
        tx.groupby("category")
        .agg(transactions=("transaction_id", "count"), frauds=("is_fraud", "sum"), total_value=("amount", "sum"))
        .reset_index()
    )
    category["fraud_rate"] = category["frauds"] / category["transactions"]

    merchant = (
        tx.groupby("merchant_id")
        .agg(transactions=("transaction_id", "count"), frauds=("is_fraud", "sum"), total_value=("amount", "sum"))
        .reset_index()
    )
    merchant["fraud_rate"] = merchant["frauds"] / merchant["transactions"]
    merchant = merchant[merchant["transactions"] >= 30].sort_values(["fraud_rate", "total_value"], ascending=False)

    daily.to_csv(REPORT_DIR / "daily_fraud_kpis.csv", index=False)
    category.to_csv(REPORT_DIR / "category_risk_summary.csv", index=False)
    merchant.head(50).to_csv(REPORT_DIR / "high_risk_merchants.csv", index=False)
    print("KPI reports saved to reports/")


if __name__ == "__main__":
    main()
