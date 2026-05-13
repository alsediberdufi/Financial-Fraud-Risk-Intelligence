from pathlib import Path
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import add_risk_features, model_columns


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"


REVIEW_COST = 5
FALSE_POSITIVE_COST = 20


def threshold_cost(y_true, risk_score, amount, threshold):
    alert = risk_score >= threshold

    missed_fraud_cost = amount[(y_true == 1) & (~alert)].sum()
    review_cost = alert.sum() * REVIEW_COST
    false_positive_cost = ((y_true == 0) & alert).sum() * FALSE_POSITIVE_COST

    fraud_count = max((y_true == 1).sum(), 1)
    clean_count = max((y_true == 0).sum(), 1)

    return {
        "threshold": threshold,
        "total_cost": missed_fraud_cost + review_cost + false_positive_cost,
        "missed_fraud_cost": missed_fraud_cost,
        "review_cost": review_cost,
        "false_positive_cost": false_positive_cost,
        "fraud_capture_rate": ((y_true == 1) & alert).sum() / fraud_count,
        "false_positive_rate": ((y_true == 0) & alert).sum() / clean_count,
        "alerts": int(alert.sum()),
    }


def label_alert(row):
    if row["is_fraud"] == 1 and row["predicted_alert"] == 1:
        return "true_positive"
    if row["is_fraud"] == 0 and row["predicted_alert"] == 1:
        return "false_positive"
    if row["is_fraud"] == 1:
        return "missed_fraud"
    return "cleared"


def train_models(X_train, y_train):
    logistic_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    forest_model = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=15,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )

    models = {
        "logistic_regression": logistic_model,
        "random_forest": forest_model,
    }

    for model in models.values():
        model.fit(X_train, y_train)

    return models


def compare_models(models, X_test, y_test):
    rows = []

    for name, model in models.items():
        risk_score = model.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "model": name,
                "roc_auc": roc_auc_score(y_test, risk_score),
                "pr_auc": average_precision_score(y_test, risk_score),
            }
        )

    metrics = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    best_model_name = metrics.iloc[0]["model"]
    return metrics, best_model_name


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    features = add_risk_features(transactions)

    X = features[model_columns()]
    y = features["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = train_models(X_train, y_train)
    metrics, best_model_name = compare_models(models, X_test, y_test)

    best_model = models[best_model_name]
    risk_score = pd.Series(best_model.predict_proba(X_test)[:, 1], index=X_test.index)
    test_amount = features.loc[X_test.index, "amount"]

    thresholds = pd.DataFrame(
        [threshold_cost(y_test, risk_score, test_amount, x / 100) for x in range(5, 96, 5)]
    )
    best_threshold = thresholds.sort_values("total_cost").iloc[0]["threshold"]

    scored = features.loc[X_test.index].copy()
    scored["risk_score"] = risk_score
    scored["predicted_alert"] = (risk_score >= best_threshold).astype(int)
    scored["alert_outcome"] = scored.apply(label_alert, axis=1)

    metrics.to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    thresholds.to_csv(REPORT_DIR / "threshold_cost_analysis.csv", index=False)
    scored.to_csv(DATA_DIR / "scored_transactions.csv", index=False)

    with (MODEL_DIR / "fraud_risk_model.pkl").open("wb") as f:
        pickle.dump(best_model, f)

    print(metrics.to_string(index=False))
    print(f"\nBest model: {best_model_name}")
    print(f"Optimal cost threshold: {best_threshold:.2f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, scored["predicted_alert"]))
    print("\nClassification report:")
    print(classification_report(y_test, scored["predicted_alert"]))


if __name__ == "__main__":
    main()