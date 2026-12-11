-- Monitoring queries for the prediction log (PostgreSQL).
-- Run them with psql, or in the Neon / Supabase / Cloud SQL query editor.

-- 1. Requests per hour, last 24 hours
SELECT date_trunc('hour', created_at) AS hour,
       count(*)                       AS requests
FROM predictions
WHERE created_at > now() - interval '24 hours'
GROUP BY hour
ORDER BY hour;

-- 2. Model latency: median and 95th percentile per day (milliseconds, model time only;
--    total request time is in the JSON request logs)
SELECT date_trunc('day', created_at)                                AS day,
       round(percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p50_ms,
       round(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p95_ms,
       count(*)                                                      AS requests
FROM predictions
GROUP BY day
ORDER BY day DESC;

-- 3. Share of requests flagged as likely failures, per day and model version.
--    A sudden change can mean the inputs have shifted, or a model problem.
SELECT date_trunc('day', created_at)                   AS day,
       model_version,
       count(*)                                        AS requests,
       round(avg(predicted_failure::int)::numeric, 4)  AS flagged_rate,
       round(avg(failure_probability)::numeric, 4)     AS mean_probability
FROM predictions
GROUP BY day, model_version
ORDER BY day DESC, model_version;

-- 4. Input drift check: daily input averages over the last 8 days (compare with training ranges in models/metadata.json)
WITH daily AS (
    SELECT created_at::date                         AS day,
           avg((inputs->>'torque_nm')::float)            AS torque_nm,
           avg((inputs->>'rotational_speed_rpm')::float) AS rpm,
           avg((inputs->>'tool_wear_min')::float)        AS tool_wear_min,
           avg((inputs->>'process_temp_k')::float - (inputs->>'air_temp_k')::float) AS temp_diff_k
    FROM predictions
    WHERE created_at > now() - interval '8 days'
    GROUP BY day
)
SELECT d.day,
       round(d.torque_nm::numeric, 2)     AS torque_nm,
       round(d.rpm::numeric, 0)           AS rpm,
       round(d.tool_wear_min::numeric, 1) AS tool_wear_min,
       round(d.temp_diff_k::numeric, 2)   AS temp_diff_k
FROM daily d
ORDER BY d.day DESC;

-- 5. Highest-risk requests in the last 24 hours
SELECT created_at, request_id, inputs->>'type' AS type,
       round(failure_probability::numeric, 3) AS probability, inputs
FROM predictions
WHERE created_at > now() - interval '24 hours'
ORDER BY failure_probability DESC
LIMIT 20;
