# Deployed results: Render

Date: 2026-12-14
Service: https://predictive-maintenance-xyr4.onrender.com

Note: this is Render's free tier (the instance sleeps after 15 minutes idle, so the first request after that is a cold start).

## Cold start

One `GET /health` after 20+ minutes with no requests, timed with PowerShell `Measure-Command`:

- Time: 47.5 s (47.512 s)
- Response: 200 `{"status":"ok","model_version":"20261211-lightgbm-engineered","database":"ok"}`

## Load test

Command: `python scripts/load_test.py --url https://predictive-maintenance-xyr4.onrender.com --requests 500` (default concurrency 5, about 5% deliberately invalid inputs, seed 0; run right after the cold-start request, so the instance was warm)

```
requests:        500
200 OK:          479
422 rejected:    21 (invalid inputs, expected)
errors:          0 (0.00%)
latency p50:     496.4 ms
latency p95:     703.7 ms
latency max:     1192.2 ms
```

Latency is measured from the client, so it includes the network round trip to Render.
