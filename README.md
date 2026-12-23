# Machine-Failure Prediction API (Predictive Maintenance)

A machine-learning service that predicts whether a milling machine is about to fail from six sensor readings, served as a validated REST API that logs every prediction to PostgreSQL for monitoring. Packaged with Docker and deployed on Google Cloud Run and Render.

It is a learning project on AI4I 2020, a public synthetic benchmark, not a production MLOps system.

## Demo

Live API (interactive docs at `/docs`):

- **Google Cloud Run** (Toronto): https://pm-api-285367623589.northamerica-northeast2.run.app/docs
<!-- - **Render** (free tier; after 15 minutes idle the first request takes about 45-50 s): https://predictive-maintenance-xyr4.onrender.com/docs -->

Try a prediction:

```bash
curl -X POST https://pm-api-285367623589.northamerica-northeast2.run.app/predict \
  -H "content-type: application/json" \
  -d '{"type":"M","air_temp_k":298.1,"process_temp_k":308.6,"rotational_speed_rpm":1551,"torque_nm":42.8,"tool_wear_min":108}'
```

The response gives `failure_probability`, `predicted_failure` (the decision at the saved threshold), `threshold`, `model_version`, `out_of_training_range` (inputs outside the training data) and `request_id`.

| Cloud Run metrics during the load test             | What drives a predicted failure (SHAP)    |
| -------------------------------------------------- | ----------------------------------------- |
| ![Cloud Run metrics](reports/cloudrun_metrics.png) | ![SHAP summary](reports/shap_summary.png) |

The model-only latency query run against the prediction log is in [`reports/monitoring.png`](reports/monitoring.png).

## Key features

- **Failure prediction.** `POST /predict` returns a failure probability and a yes/no decision. The decision threshold favours catching failures over avoiding false alarms. On the held-out test set the model catches 84% of failures, and 92% of its alerts are real.
- **Strict input validation.** Unknown product types, impossible readings (for example process temperature below air temperature) and unknown fields are rejected with a 422. Readings outside the training range are flagged in the response.
- **Monitoring.** Every prediction is logged to PostgreSQL. Ready-made SQL queries report traffic, latency, alert rate by model version, input drift and the highest-risk requests.
- **Health and logging.** `GET /health` reports model, database and prediction-log status. Every request is logged as one JSON line.
- **Reproducible training.** One command downloads the data, compares models with cross-validation, picks a threshold, evaluates once on a held-out test set, and saves the model with its metadata. MLflow tracks every run.
- **Deployed twice from one image.** The same image runs on Render and on Cloud Run, with the database secret held in Secret Manager. Load tests were run on both.

## Results

On the held-out test set (2,000 readings, 68 failures), the deployed LightGBM model reached **PR-AUC 0.904** (baseline 0.034), caught **57 of 68 failures** (recall 0.84) and raised **5 false alarms** (precision 0.92). On Cloud Run, a 500-request smoke test ran at **86 ms p95** with no errors. Details: [design and internals](docs/DESIGN.md#ml-implementation).

## Tech stack

| Layer                               | Tools                                                                                                         |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Models                              | scikit-learn (logistic regression), XGBoost, LightGBM (deployed)                                              |
| Experiment tracking and explanation | MLflow, SHAP                                                                                                  |
| API                                 | FastAPI, Pydantic, Uvicorn                                                                                    |
| Database                            | PostgreSQL ([Neon](https://neon.tech) in production, `postgres:16` locally), psycopg 3 with a connection pool |
| Infrastructure                      | Docker, Docker Compose, Google Cloud Run, Artifact Registry, Secret Manager, Render                           |
| CI                                  | GitHub Actions: tests against a Postgres service container, then an image build and a smoke test              |

## Getting started

Requires Python 3.12+ (Docker optional, for a local Postgres prediction log).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload        # API docs at http://localhost:8000/docs
pytest -q                            # 36 tests
```

With a local Postgres log: `docker compose up --build`. To retrain: `python -m pm.train --download`.

## Documentation

- [Design and internals](DESIGN.md): architecture, training pipeline and decisions, full results, configuration, testing, deployment on Render and Cloud Run, limitations, project structure
