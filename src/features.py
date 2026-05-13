import pandas as pd


def add_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["transaction_time"] = pd.to_datetime(data["transaction_time"])
    data = data.sort_values(["customer_id", "transaction_time"]).reset_index(drop=True)

    data["hour"] = data["transaction_time"].dt.hour
    data["day_of_week"] = data["transaction_time"].dt.dayofweek
    data["is_night"] = ((data["hour"] <= 5) | (data["hour"] >= 23)).astype(int)
    data["is_weekend"] = data["day_of_week"].isin([5, 6]).astype(int)
    data["is_international"] = (data["region"] == "international").astype(int)
    data["is_card_not_present"] = (data["channel"] == "card_not_present").astype(int)
    data["is_unknown_device"] = (data["device"] == "unknown").astype(int)

    customer_avg = data.groupby("customer_id")["amount"].transform(lambda s: s.expanding().mean().shift())
    customer_std = data.groupby("customer_id")["amount"].transform(lambda s: s.expanding().std().shift())
    data["customer_avg_amount_prior"] = customer_avg.fillna(data["amount"].median())
    data["amount_vs_customer_avg"] = data["amount"] / data["customer_avg_amount_prior"].clip(lower=1)
    data["customer_amount_z"] = (
        (data["amount"] - data["customer_avg_amount_prior"]) / customer_std.replace(0, pd.NA)
    ).fillna(0)

    data["customer_txn_count_prior"] = data.groupby("customer_id").cumcount()
    data["merchant_txn_count_prior"] = data.groupby("merchant_id").cumcount()

    for window in ["1h", "24h"]:
        rolled = (
            data.set_index("transaction_time")
            .groupby("customer_id")["transaction_id"]
            .rolling(window)
            .count()
            .reset_index(level=0, drop=True)
            .sort_index()
        )
        data[f"customer_txn_count_{window}"] = rolled.to_numpy()

    merchant_prior_fraud_rate = (
        data.groupby("merchant_id")["is_fraud"]
        .transform(lambda s: s.expanding().mean().shift())
        .fillna(data["is_fraud"].mean())
    )
    data["merchant_prior_fraud_rate"] = merchant_prior_fraud_rate

    return data


def model_columns() -> list[str]:
    return [
        "amount",
        "hour",
        "day_of_week",
        "is_night",
        "is_weekend",
        "is_international",
        "is_card_not_present",
        "is_unknown_device",
        "customer_avg_amount_prior",
        "amount_vs_customer_avg",
        "customer_amount_z",
        "customer_txn_count_prior",
        "merchant_txn_count_prior",
        "customer_txn_count_1h",
        "customer_txn_count_24h",
        "merchant_prior_fraud_rate",
    ]
