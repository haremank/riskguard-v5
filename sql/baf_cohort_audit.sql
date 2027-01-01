-- 单文件 3-CTE DuckDB 数据体检 SQL（100% 基于 Feedzai BAF Base.parquet 真实列）
-- 执行前须通过 verify_baf_schema.py 核验 df.columns；哨兵负值全部先转 NULL

WITH clean AS (
    SELECT
        month,
        fraud_bool,
        customer_age,
        CASE WHEN customer_age >= 50 THEN '50+' ELSE '<50' END AS age_group,
        income,
        employment_status,
        proposed_credit_limit,
        credit_risk_score,
        foreign_request,
        email_is_free,
        device_distinct_emails_8w,
        date_of_birth_distinct_emails_4w,
        NULLIF(prev_address_months_count, -1) AS prev_addr_m,
        NULLIF(current_address_months_count, -1) AS curr_addr_m,
        NULLIF(bank_months_count, -1) AS bank_m,
        NULLIF(session_length_in_minutes, -1) AS session_min,
        NULLIF(device_distinct_emails_8w, -1) AS dev_emails_8w,
        CASE WHEN intended_balcon_amount < 0 THEN NULL ELSE intended_balcon_amount END AS intended_bal,
        GREATEST(velocity_6h, 0) AS vel_6h_clamped,
        velocity_24h,
        velocity_4w
    FROM read_parquet('data/Base.parquet')
),
monthly_cohort AS (
    SELECT
        month,
        COUNT(*) AS n_rows,
        SUM(fraud_bool) AS n_fraud,
        ROUND(AVG(fraud_bool), 5) AS fraud_rate,
        ROUND(AVG(proposed_credit_limit), 2) AS avg_limit,
        ROUND(AVG(CASE WHEN fraud_bool = 1 THEN proposed_credit_limit END), 2) AS avg_limit_fraud,
        ROUND(AVG(CASE WHEN fraud_bool = 0 THEN proposed_credit_limit END), 2) AS avg_limit_good,
        MIN(proposed_credit_limit) AS min_limit,
        ROUND(AVG(CASE WHEN prev_addr_m IS NULL THEN 1.0 ELSE 0.0 END), 4) AS miss_prev_addr,
        ROUND(AVG(CASE WHEN intended_bal IS NULL THEN 1.0 ELSE 0.0 END), 4) AS miss_intended_bal
    FROM clean
    GROUP BY month
    ORDER BY month
),
age_baseline AS (
    SELECT
        age_group,
        COUNT(*) AS n_rows,
        SUM(fraud_bool) AS n_fraud,
        ROUND(AVG(fraud_bool), 5) AS fraud_rate,
        ROUND(AVG(proposed_credit_limit), 2) AS avg_limit
    FROM clean
    WHERE month IN (0, 1, 2, 3)
    GROUP BY age_group
)
SELECT 'MONTHLY_COHORT' AS section, CAST(month AS VARCHAR) AS bucket,
       n_rows, n_fraud, fraud_rate, avg_limit, avg_limit_fraud, avg_limit_good,
       min_limit, miss_prev_addr, miss_intended_bal
FROM monthly_cohort
UNION ALL
SELECT 'AGE_BASELINE_M0_3' AS section, age_group AS bucket,
       n_rows, n_fraud, fraud_rate, avg_limit, NULL, NULL, NULL, NULL, NULL
FROM age_baseline;
