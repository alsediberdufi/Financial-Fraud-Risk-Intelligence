# Financial Fraud Risk Intelligence

End-to-end fraud analytics project for detecting suspicious financial transactions, assigning risk scores, reducing false positives, and supporting analyst review decisions through an interactive monitoring dashboard.

## Project Objective

Financial institutions need to identify fraudulent transactions quickly without overwhelming review teams or blocking too many legitimate customers. This project builds a fraud-risk workflow that combines transaction behavior analysis, machine learning, cost-based threshold optimization, and executive reporting.

## Business Questions

- Which transaction types, categories, regions, and channels show the highest fraud risk?
- Which model best separates fraudulent and legitimate transactions?
- What risk-score threshold balances fraud detection with false positive cost?
- Which alerts should be prioritized for analyst review?
- How much business cost is created by missed fraud, investigations, and false positives?

## Tools Used

- Python
- pandas and NumPy
- scikit-learn
- Plotly
- Streamlit
- SQL

## Dataset

The project uses a generated financial transaction dataset with 80,000 transactions. Each record includes customer, merchant, transaction amount, timestamp, category, device, region, channel, and confirmed fraud label.

Key dataset fields:

- `transaction_id`
- `transaction_time`
- `customer_id`
- `merchant_id`
- `category`
- `device`
- `region`
- `channel`
- `amount`
- `is_fraud`

## Methodology

1. Generated a realistic transaction dataset with fraud patterns across amount, timing, merchant risk, region, channel, and device type.
2. Built fraud-risk features including customer transaction velocity, amount deviation, prior merchant fraud rate, night transactions, international activity, and card-not-present indicators.
3. Compared Logistic Regression and Random Forest fraud scoring models.
4. Evaluated models using ROC-AUC, PR-AUC, precision, recall, F1-score, and confusion matrix.
5. Optimized the operating threshold using business cost assumptions for missed fraud, manual review, and customer friction.
6. Created a Streamlit dashboard for fraud monitoring and alert review.
7. Wrote SQL queries for daily fraud KPIs, high-risk merchants, alert quality, and analyst queues.

## Model Performance

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| Logistic Regression | 0.912 | 0.487 |
| Random Forest | 0.917 | 0.475 |

The final model selection prioritized PR-AUC because fraud detection is an imbalanced classification problem where performance on the minority fraud class matters more than overall accuracy.

## Key Results

- Transactions analyzed: 80,000
- Confirmed fraud rate: 4.32%
- Confirmed fraud value: $1.62M
- Selected operating threshold: 0.70
- Alerts generated: 1,553
- Fraud capture rate: 65.35%
- False positive rate: 5.17%
- Estimated total business cost at selected threshold: $61,976

## Dashboard

The Streamlit dashboard includes explanations under each visual so the analysis can be presented clearly in an interview.

Dashboard sections:

- Portfolio KPIs: transaction volume, fraud rate, fraud value, alert count, and fraud capture rate
- Daily fraud trend: monitors changes in fraud rate over time
- Fraud rate by category: identifies the riskiest transaction categories
- Risk score distribution: compares model scores for fraud and non-fraud transactions
- Business cost by threshold: shows the cost tradeoff behind the selected threshold
- Alert quality: separates true positives, false positives, missed fraud, and cleared transactions
- High-risk alert queue: lists transactions prioritized for manual review

## Dashboard Screenshots

### 1. KPI Overview and Fraud Trends

![KPI Overview and Fraud Trends](assets/dashboard/dashboard-kpi-and-fraud-trends.png)

This view summarizes the main fraud monitoring KPIs: total transactions, confirmed fraud rate, confirmed fraud value, model alerts, and fraud capture rate. It also shows the daily fraud rate trend and fraud rate by transaction category, helping identify time-based spikes and high-risk transaction segments.

### 2. Risk Score Distribution and Threshold Cost

![Risk Score Distribution and Threshold Cost](assets/dashboard/risk-score-and-threshold-cost.png)

This section compares model risk scores across fraudulent and legitimate transactions. The threshold cost chart shows why the operating threshold was selected using business cost instead of accuracy alone, balancing missed fraud, manual review effort, and false positive cost.

### 3. Alert Quality Breakdown

![Alert Quality Breakdown](assets/dashboard/alert-quality-breakdown.png)

This chart separates transactions into cleared cases, false positives, true positives, and missed fraud. I used this view to evaluate whether the alert queue was useful for analysts or producing too many low-value reviews.

### 4. High-Risk Alert Queue

![High-Risk Alert Queue](assets/dashboard/high-risk-alert-queue.png)

This table lists the highest-risk transactions prioritized for manual review. It includes transaction details such as customer, merchant, category, region, channel, amount, risk score, and alert outcome so an analyst can quickly investigate suspicious activity.

## How The Project Works

```text
Generate transaction data
        |
        v
Create fraud-risk features
        |
        v
Train and compare fraud scoring models
        |
        v
Select the best model using PR-AUC
        |
        v
Optimize the alert threshold using business cost
        |
        v
Score transactions and classify alert outcomes
        |
        v
Build KPI reports and SQL analysis outputs
        |
        v
Display insights in the Streamlit dashboard
```

The workflow starts by creating a transaction dataset, then builds risk features such as customer behavior, amount deviation, transaction timing, merchant risk, region, and payment channel. The model assigns each transaction a fraud risk score, and the threshold analysis chooses the alert trigger that minimizes expected business cost. The final dashboard turns the scored transactions into monitoring KPIs, fraud trend analysis, alert quality analysis, and a high-risk review queue.

## How To Run

### Windows PowerShell

From the project folder:

```powershell
.\run_project.ps1
```

```bash
./run_project.sh
```

Then open:

```text
http://localhost:8501
```

## Notes


I used the cost-optimized threshold of 0.70 as the initial alert trigger. I monitored false positives by category, channel, region, and merchant weekly. I prioritized manual review for transactions with high amount deviation, international activity, card-not-present payments, unknown device type, and elevated merchant prior fraud rate.


- I used PR-AUC instead of accuracy because fraud is rare and class imbalance makes accuracy misleading.
- I included a cost-based threshold because the best model score is not always the best business decision.
- I separated alert outcomes into true positives, false positives, missed fraud, and cleared transactions to evaluate operational impact.
- I built both technical and business-facing outputs: model metrics, SQL KPIs, executive summary, and dashboard.
