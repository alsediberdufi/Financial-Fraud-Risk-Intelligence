-- Portfolio SQL queries for fraud detection and risk analytics.

-- 1. Daily fraud monitoring KPIs
SELECT
    CAST(transaction_time AS DATE) AS transaction_date,
    COUNT(*) AS transactions,
    SUM(is_fraud) AS confirmed_frauds,
    SUM(amount) AS transaction_value,
    SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END) AS confirmed_fraud_value,
    AVG(is_fraud) AS fraud_rate
FROM transactions
GROUP BY CAST(transaction_time AS DATE)
ORDER BY transaction_date;

-- 2. Highest risk merchants with enough volume
SELECT
    merchant_id,
    COUNT(*) AS transactions,
    SUM(is_fraud) AS confirmed_frauds,
    AVG(is_fraud) AS fraud_rate,
    SUM(amount) AS transaction_value
FROM transactions
GROUP BY merchant_id
HAVING COUNT(*) >= 30
ORDER BY fraud_rate DESC, transaction_value DESC;

-- 3. Alert quality by model outcome
SELECT
    alert_outcome,
    COUNT(*) AS transactions,
    SUM(amount) AS transaction_value,
    AVG(risk_score) AS avg_risk_score
FROM scored_transactions
GROUP BY alert_outcome
ORDER BY transactions DESC;

-- 4. Analyst alert queue
SELECT
    transaction_id,
    transaction_time,
    customer_id,
    merchant_id,
    category,
    region,
    channel,
    amount,
    risk_score
FROM scored_transactions
WHERE predicted_alert = 1
ORDER BY risk_score DESC, amount DESC;
