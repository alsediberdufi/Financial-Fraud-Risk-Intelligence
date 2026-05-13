# Financial Fraud Risk Intelligence: Executive Summary

## Objective

I built a fraud risk workflow that identifies suspicious transactions, assigns risk scores, and selects an alert threshold based on business cost.

## Dataset

- Transactions analyzed: 80,000
- Confirmed fraud cases: 3,453
- Fraud rate: 4.32%
- Total transaction value: $6.72M

## Model Results

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| Logistic Regression | 0.912 | 0.487 |
| Random Forest | 0.917 | 0.475 |

I selected the logistic regression model because it produced the strongest precision-recall performance. I used PR-AUC as the main comparison metric because fraud is rare and class imbalance makes accuracy less useful.

## Cost-Based Threshold

I used a risk-score threshold of 0.70 as the initial alert trigger.

At this threshold:

- Fraud capture rate: 65.35%
- False positive rate: 5.17%
- Alerts sent to review: 1,553
- Estimated missed fraud cost: $34,431
- Estimated review cost: $7,765
- Estimated false positive cost: $19,780
- Total estimated cost: $61,976

## Recommendation

I monitored false positives by merchant, category, channel, and region. I prioritized manual review for high-amount card-not-present transactions, international transactions, unknown-device transactions, and merchants with elevated prior fraud rates.