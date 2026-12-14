# Deployed results: Google Cloud Run

Service: https://pm-api-285367623589.northamerica-northeast2.run.app

Deployment: Cloud Run, region northamerica-northeast2 (Toronto), image `pm-api:v1` from Artifact Registry, service account `pm-api`, `DATABASE_URL` from Secret Manager (`pm-database-url`). Container limits: 1 vCPU, 1 GiB memory; min 0, max 2 instances.

The prediction log is the same Neon database the Render service uses; rows have no column for the deployment that wrote them, so runs are separated by time window.

## Load test

Date: 2026-12-14, started 16:58:43 UTC, from a laptop in Toronto, so request latency includes the network round trip.

Command: `python scripts/load_test.py --url https://pm-api-285367623589.northamerica-northeast2.run.app --requests 500` (default concurrency 5, about 5% deliberately invalid inputs, seed 0). The script sends one warm-up prediction before the 500 timed requests; it is logged to the database but not counted in the output.

```
requests:        500
200 OK:          479
422 rejected:    21 (invalid inputs, expected)
errors:          0 (0.00%)
latency p50:     68.7 ms
latency p95:     86.3 ms
latency max:     130.1 ms
```

- `GET /health` after the test: `rows_written` 480, `rows_dropped` 0, `queue_size` 0.
- Rows in Neon since 16:58:43 UTC: 480 (479 timed requests + 1 warm-up).
- Model-only latency (`sql/monitoring.sql` query 2, this run): p50 15.46 ms, p95 35.17 ms.
- Cold start: not measured.
- Screenshot: `reports/cloudrun_metrics.png` (Cloud Run metrics during the test).
