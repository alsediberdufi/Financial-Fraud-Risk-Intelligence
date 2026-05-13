from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def generate_transactions(n_transactions: int = 80_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    n_customers = 6_000
    n_merchants = 450
    categories = np.array(
        ["grocery", "fuel", "electronics", "travel", "entertainment", "cash_out", "online", "luxury"]
    )
    devices = np.array(["mobile", "desktop", "pos", "unknown"])
    regions = np.array(["north", "south", "east", "west", "central", "international"])
    channels = np.array(["card_present", "card_not_present", "wallet", "bank_transfer"])

    customer_ids = rng.integers(1, n_customers + 1, n_transactions)
    merchant_ids = rng.integers(1, n_merchants + 1, n_transactions)
    category = rng.choice(categories, n_transactions, p=[0.21, 0.13, 0.12, 0.09, 0.11, 0.08, 0.21, 0.05])
    device = rng.choice(devices, n_transactions, p=[0.55, 0.24, 0.17, 0.04])
    region = rng.choice(regions, n_transactions, p=[0.18, 0.18, 0.17, 0.17, 0.22, 0.08])
    channel = rng.choice(channels, n_transactions, p=[0.38, 0.34, 0.19, 0.09])

    start = pd.Timestamp("2025-01-01")
    minutes = np.sort(rng.integers(0, 120 * 24 * 60, n_transactions))
    event_time = start + pd.to_timedelta(minutes, unit="m")

    base_amount = rng.lognormal(mean=3.45, sigma=0.85, size=n_transactions)
    category_multiplier = pd.Series(category).map(
        {
            "grocery": 0.75,
            "fuel": 0.85,
            "electronics": 2.2,
            "travel": 3.1,
            "entertainment": 1.1,
            "cash_out": 1.8,
            "online": 1.25,
            "luxury": 5.0,
        }
    ).to_numpy()
    amount = np.round(base_amount * category_multiplier, 2)

    hour = pd.Series(event_time).dt.hour.to_numpy()
    is_night = ((hour <= 5) | (hour >= 23)).astype(int)
    is_international = (region == "international").astype(int)
    is_cnp = (channel == "card_not_present").astype(int)
    is_unknown_device = (device == "unknown").astype(int)
    risky_category = np.isin(category, ["cash_out", "luxury", "electronics", "travel"]).astype(int)

    customer_risk = rng.beta(1.2, 18, n_customers + 1)
    merchant_risk = rng.beta(1.5, 22, n_merchants + 1)

    amount_z = (np.log1p(amount) - np.log1p(amount).mean()) / np.log1p(amount).std()
    fraud_logit = (
        -5.4
        + 0.95 * amount_z
        + 0.72 * is_night
        + 1.05 * is_international
        + 0.65 * is_cnp
        + 0.85 * is_unknown_device
        + 0.55 * risky_category
        + 7.0 * customer_risk[customer_ids]
        + 5.5 * merchant_risk[merchant_ids]
    )
    fraud_probability = 1 / (1 + np.exp(-fraud_logit))
    is_fraud = rng.binomial(1, np.clip(fraud_probability, 0, 0.85))

    fraud_boost = np.where(is_fraud == 1, rng.uniform(1.25, 3.8, n_transactions), 1.0)
    amount = np.round(amount * fraud_boost, 2)

    df = pd.DataFrame(
        {
            "transaction_id": np.arange(1, n_transactions + 1),
            "transaction_time": event_time,
            "customer_id": customer_ids,
            "merchant_id": merchant_ids,
            "category": category,
            "device": device,
            "region": region,
            "channel": channel,
            "amount": amount,
            "is_fraud": is_fraud,
        }
    )
    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    transactions = generate_transactions()
    transactions.to_csv(DATA_DIR / "transactions.csv", index=False)

    summary = transactions.agg(
        transactions=("transaction_id", "count"),
        frauds=("is_fraud", "sum"),
        total_amount=("amount", "sum"),
    )
    print(summary.to_string())
    print(f"Saved {DATA_DIR / 'transactions.csv'}")


if __name__ == "__main__":
    main()
