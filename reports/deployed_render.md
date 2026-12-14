# Deployed results: Render

Service: https://predictive-maintenance-xyr4.onrender.com

Note: this is Render's free tier (a small CPU share; the instance sleeps after 15 minutes idle, so the first request after that is a cold start).

All load tests: `python scripts/load_test.py --url https://predictive-maintenance-xyr4.onrender.com --requests 500` (default concurrency 5, about 5% deliberately invalid inputs, seed 0), from a laptop in Toronto, so request latency includes the network round trip. The script sends one warm-up prediction before the 500 timed requests; that request is logged to the database but not counted in the output.

## Cold start

Date: 2026-12-14. One `GET /health` after 20+ minutes with no requests, timed with PowerShell `Measure-Command`:

- Time: 47.5 s (47.512 s)
- Response: 200 `{"status":"ok","model_version":"20261211-lightgbm-engineered","database":"ok"}`

## Run 1: before the logging fix

Date: 2026-12-14 (run right after the cold-start request, so the instance was warm). Each prediction was logged with its own `INSERT` in a FastAPI background task (connection pool max 4, 2 s wait).

```
requests:        500
200 OK:          479
422 rejected:    21 (invalid inputs, expected)
errors:          0 (0.00%)
latency p50:     496.4 ms
latency p95:     703.7 ms
latency max:     1192.2 ms
```

- Rows in Neon: 411 for 479 successful timed requests (about 14% lost).
- Render logs: `prediction log write failed: couldn't get a connection after 2.00 sec`
- Model-only latency (`sql/monitoring.sql` query 2, 411 rows): p50 109.43 ms, p95 304.33 ms.

## Run 2: after the logging fix (batched writes)

Date: 2026-12-14, started 15:17:53 UTC. Rows are queued in memory and written by one writer thread in batches of up to 100 rows (or every 1 s) in a single transaction.

```
requests:        500
200 OK:          479
422 rejected:    21 (invalid inputs, expected)
errors:          0 (0.00%)
latency p50:     404.9 ms
latency p95:     601.0 ms
latency max:     1103.5 ms
```

- `GET /health` after the test: `rows_written` 480, `rows_dropped` 0, `queue_size` 0 (counters reset on deploy, so they cover every prediction since the deploy).
- Rows in Neon since 15:17:53 UTC: 480 (479 timed requests + 1 warm-up).
- Model-only latency (query 2's percentiles on rows since 15:17:53 UTC, 480 rows): p50 106.77 ms, p95 298.89 ms. Screenshot: `reports/monitoring.png`.
