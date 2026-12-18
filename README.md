# Predictive Maintenance: machine-failure prediction service

A machine-learning service that predicts whether a milling machine is about to fail, from six readings: product type, air and process temperature, rotational speed, torque and tool wear. It is served as a validated REST API that logs every prediction to PostgreSQL for monitoring. It is packaged with Docker and deployed twice from the same image, on Render and on Google Cloud Run.

**The problem.** Factories lose time and money when machines break down unexpectedly. Maintenance is usually done after a failure or on a fixed schedule. Predictive maintenance uses sensor readings to estimate which machines are likely to fail soon, so they can be inspected first. Maintenance-management software (work orders, assets, sites) records what happens after a failure. This project builds the piece such software would add: a service that flags likely failures before the breakdown, so a work order can be raised.

It is a learning project on a public synthetic benchmark, not a production MLOps system.

## Demo

Live API (interactive docs at `/docs`):

- **Google Cloud Run** (Toronto): https://pm-api-285367623589.northamerica-northeast2.run.app/docs
- **Render** (free tier; after 15 minutes idle the first request takes about 45-50 s): https://predictive-maintenance-xyr4.onrender.com/docs

Try a prediction:

```bash
curl -X POST https://pm-api-285367623589.northamerica-northeast2.run.app/predict \
  -H "content-type: application/json" \
  -d '{"type":"M","air_temp_k":298.1,"process_temp_k":308.6,"rotational_speed_rpm":1551,"torque_nm":42.8,"tool_wear_min":108}'
```

The response gives `failure_probability`, `predicted_failure` (the decision at the saved threshold), `threshold`, `model_version`, `out_of_training_range` (inputs outside the training data) and `request_id`.

| Cloud Run metrics during the load test | What drives a predicted failure (SHAP) |
| --- | --- |
| ![Cloud Run metrics](reports/cloudrun_metrics.png) | ![SHAP summary](reports/shap_summary.png) |

The model-only latency query run against the prediction log is in [`reports/monitoring.png`](reports/monitoring.png).

## Key features

- **Failure prediction.** `POST /predict` returns a failure probability and a yes/no decision. The decision threshold favours catching failures over avoiding false alarms. On the held-out test set the model catches 84% of failures, and 92% of its alerts are real.
- **Strict input validation.** Unknown product types, impossible readings (for example process temperature below air temperature) and unknown fields are rejected with a 422. Readings outside the training range are flagged in the response.
- **Monitoring.** Every prediction is logged to PostgreSQL. Ready-made SQL queries report traffic, latency, alert rate by model version, input drift and the highest-risk requests.
- **Health and logging.** `GET /health` reports model, database and prediction-log status. Every request is logged as one JSON line.
- **Reproducible training.** One command downloads the data, compares models with cross-validation, picks a threshold, evaluates once on a held-out test set, and saves the model with its metadata. MLflow tracks every run.
- **Deployed twice from one image.** The same image runs on Render and on Cloud Run, with the database secret held in Secret Manager. Load tests were run on both.

## Tech stack

| Layer | Tools |
| --- | --- |
| Models | scikit-learn (logistic regression), XGBoost, LightGBM (deployed) |
| Experiment tracking and explanation | MLflow, SHAP |
| API | FastAPI, Pydantic, Uvicorn |
| Database | PostgreSQL ([Neon](https://neon.tech) in production, `postgres:16` locally), psycopg 3 with a connection pool |
| Infrastructure | Docker, Docker Compose, Google Cloud Run, Artifact Registry, Secret Manager, Render |
| CI | GitHub Actions: tests against a Postgres service container, then an image build and a smoke test |

## How it works

```mermaid
flowchart LR
  subgraph Training [Training, offline]
    D[(ai4i2020.csv)] --> V[Validate schema and ranges]
    V --> CV[5-fold CV: 3 models x 2 feature sets]
    CV --> T[Compare models by CV PR-AUC, choose threshold]
    T --> E[Evaluate once on held-out 20%]
    E --> M[models/model.joblib + metadata.json]
    CV -.-> ML[(MLflow)]
    E -.-> ML
  end
  subgraph Serving [Serving: same Docker image on Render and on Cloud Run]
    C[Client] -->|POST /predict| A[FastAPI: validate input]
    A --> P[Model: probability + decision]
    P --> C
    A -.-> L[JSON request logs to stdout]
  end
  P -.->|queue, batched writes| PG[(Neon PostgreSQL prediction log, shared)]
  M --> P
  ENV1[Render: DATABASE_URL environment variable] --> A
  ENV2[Cloud Run: DATABASE_URL from Secret Manager] --> A
```

**Training** (`pm/`) runs offline. The trained model and its metadata (threshold, feature list, training ranges, version) are committed to `models/` and copied into the image.

- `data.py` loads the CSV and validates it: required columns, no missing values, known product types, physically plausible ranges, 0/1 labels, and process temperature not below air temperature. It also reports rows where the label disagrees with the failure-type flags (a known quirk of the published data) but keeps them.
- `features.py` adds three physics-based features: temperature difference, mechanical power (torque x angular speed) and tool strain (tool wear x torque).
- `train.py` holds out the test set, compares models, chooses the threshold, evaluates once, writes `models/` and `reports/`, and logs everything to MLflow.

**Serving** (`app/`) is a FastAPI service.

- `POST /predict` validates the input with Pydantic, runs the model and returns the result.
- `GET /health` reports whether the model is loaded and its version, the database status, and prediction-log counters since startup (`rows_written`, `rows_dropped`, `queue_size`). It returns 503 if the model isn't loaded.
- **Prediction logging** (`app/db.py`) is kept off the request path. A request only puts its row on a bounded in-memory queue (10,000 rows). One writer thread inserts up to 100 rows at a time, or whatever has arrived after 1 s, in a single transaction. A failed batch is retried once, then counted as dropped. The database never slows a prediction down, and a database failure never fails a request.
- `sql/monitoring.sql` holds the monitoring queries: requests per hour, p50/p95 latency, alert rate by model version, daily input averages (drift check) and the highest-risk requests.

## ML implementation

### Dataset

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI, CC BY 4.0): 10,000 rows of synthetic data modelled on a real milling process, with the label `Machine failure`. Real deployments would use time-series sensor data from the actual machines.

### Technical decisions

**Metrics: PR-AUC, recall and precision, not accuracy.** Failures are rare (3.39%). A model that always predicts "no failure" is 96.6% accurate and catches nothing. So models are compared on PR-AUC and judged on recall and precision for the failure class. These numbers are noisier than accuracy because they rest on few failures (68 in the test set).

**No leakage from the failure-type columns.** The dataset has five columns naming the failure type (TWF, HDF, PWF, OSF, RNF). They are only known after a failure and almost define the label, so they are dropped from the inputs, along with the row and product IDs. A test checks this (`tests/test_data.py`). The columns are kept only to analyse which kinds of failure the model misses.

**Threshold chosen for F2, on training data only.** A missed failure costs more than a false alarm, so the decision threshold maximises F2, which weights recall twice as much as precision. It is chosen on out-of-fold predictions from the training data (0.617), never on the test set. The trade-off is more false alarms than a threshold tuned for F1 would give.

**Class imbalance handled with class weights**, rather than resampling.

**LightGBM fixed with `--model`.** LightGBM and XGBoost tie in cross-validation (0.862 vs 0.865 PR-AUC, within one standard deviation), and the automatic pick flipped between Windows and Linux runs. The model is fixed with `--model lightgbm` so training is reproducible. This was decided from the CV results alone, without looking at the test set, and it is a convention, not evidence that LightGBM is better.

**Prediction logging in batches.** The first version wrote each prediction with its own `INSERT`, from a pool of 4 connections with a 2 s wait. In the Render load test 479 predictions succeeded but only 411 rows reached the database (about 14% lost, with `couldn't get a connection after 2.00 sec` in the logs). With the queue and batched writes, the same test logged all 480 rows (479 timed requests plus one warm-up) with none dropped. Rows can still be lost if the queue fills, a batch fails twice, or the instance is killed before the queue is written out. These losses show up in `rows_dropped` on `GET /health` rather than being hidden.

### Results

20% of the data (2,000 rows, 68 failures) was held out as a test set and used once.

**Model comparison** (stratified 5-fold cross-validation on the other 80%, PR-AUC, mean ± sd):

| Model | Raw features | + engineered features |
| --- | --- | --- |
| Logistic regression | 0.441 ± 0.030 | 0.459 ± 0.042 |
| XGBoost | 0.750 ± 0.036 | 0.865 ± 0.032 |
| LightGBM | 0.769 ± 0.039 | **0.862 ± 0.028** (deployed) |

**Test set** (LightGBM with engineered features, threshold 0.617):

| Metric | Model | Always "no failure" |
| --- | --- | --- |
| PR-AUC | **0.904** | 0.034 |
| Recall (failures caught) | **0.838** (57 of 68) | 0 |
| Precision (alerts that were real) | **0.919** (5 false alarms) | n/a |
| ROC-AUC | 0.985 | 0.5 |
| Accuracy (not used to choose) | 0.992 | 0.966 |

**What the results say**

- Tree models beat logistic regression by a wide margin. Failures depend on combinations of conditions (for example low speed together with a small temperature gap), which trees capture and a linear model doesn't.
- The engineered features add about 0.10 PR-AUC. Part of that gain comes from how this synthetic dataset was generated: its failure rules use very similar quantities, so real data would likely show a smaller gain.
- **Tool-wear failures are mostly missed.** By failure type, the model catches heat dissipation 29 of 29, overstrain 16 of 16 and power 12 of 13, but tool wear only 2 of 10, and 0 of the 2 failures with no recorded type. Tool-wear failures happen at a random point between 200 and 240 minutes of wear. A single reading can show the tool is in the risky range, but not when it will fail. Catching these would need time-series data or a maintenance rule (replace tools before 200 minutes), not a better classifier.
- With only 68 failures in the test set, one more or one fewer missed failure moves recall by about 1.5 points.
- SHAP shows high tool wear, low rotational speed, high torque and a small temperature difference pushing predictions towards failure, which matches how the failure types are defined.

Full tables: [`reports/results.md`](reports/results.md) · exploration: [`reports/eda.md`](reports/eda.md)

### Deployed performance

Same load test on both services, 2026-12-14, from a laptop in Toronto (`scripts/load_test.py`, 500 requests, 5 concurrent, about 5% deliberately invalid):

| Measure | Render (free tier) | Cloud Run (Toronto, 1 vCPU, 1 GiB) |
| --- | --- | --- |
| End-to-end latency p50 / p95 | 404.9 / 601.0 ms | 68.7 / 86.3 ms |
| Model-only latency p50 / p95 (from the prediction log) | 106.77 / 298.89 ms | 15.46 / 35.17 ms |
| Errors | 0 of 500 | 0 of 500 |
| Invalid inputs rejected with 422 | 21 | 21 |
| Prediction-log rows written / dropped | 480 / 0 | 480 / 0 |
| Cold start | 47.5 s after 20+ min idle | not measured |

Model-only latency excludes the network and is about 7 times lower on Cloud Run. That points to CPU: Render's free tier gives a small CPU share, while the Cloud Run service has a full vCPU. Render was chosen because it needs no payment card.

Full results: [`reports/deployed_render.md`](reports/deployed_render.md) · [`reports/deployed_cloudrun.md`](reports/deployed_cloudrun.md)

## Getting started

### Prerequisites

- Python 3.12+
- Docker (optional, for the API with a local Postgres log)

### Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

`requirements.txt` holds only what the API container needs. `requirements-dev.txt` adds MLflow, SHAP, matplotlib and the test tools.

### Environment variables

All are optional for a local run.

| Variable | Used by | Purpose | Default |
| --- | --- | --- | --- |
| `DATABASE_URL` | API | Postgres connection string for the prediction log. If unset, predictions still work and logging is disabled. | unset |
| `MODEL_DIR` | API | Folder with `model.joblib` and `metadata.json` | `models` |
| `LOG_LEVEL` | API | Log level | `INFO` |
| `PORT` | Docker image | Port Uvicorn listens on (Cloud Run sets it) | `8080` |
| `MLFLOW_TRACKING_URI` | Training | Where MLflow stores runs | `sqlite:///mlflow.db` |
| `TEST_DATABASE_URL` | Tests | Enables the two tests that write to a real Postgres | unset |

### Train the model

The trained model is already committed in `models/`, so this step is only needed to retrain.

```bash
python -m pm.train --download        # downloads the data, trains, saves models/ and reports/
python -m pm.train --model lightgbm  # reproduces the deployed model
python -m pm.eda                     # writes reports/eda.md
mlflow ui --backend-store-uri sqlite:///mlflow.db     # browse runs at http://localhost:5000
```

### Run the API locally

Without a database:

```bash
uvicorn app.main:app --reload        # API docs at http://localhost:8000/docs
```

With a local Postgres prediction log (Docker):

```bash
docker compose up --build
curl localhost:8080/health
curl -X POST localhost:8080/predict -H "content-type: application/json" \
  -d '{"type":"M","air_temp_k":298.1,"process_temp_k":308.6,"rotational_speed_rpm":1551,"torque_nm":42.8,"tool_wear_min":108}'
python scripts/load_test.py --url http://localhost:8080 --requests 200
```

The API creates the `predictions` table on startup.

## Testing

```bash
pytest -q
```

The tests use a small generated frame with the AI4I columns (`tests/conftest.py`), so they don't need the real data. The 36 tests cover:

- **Data and features** (`test_data.py`): validation rules, the leakage check that failure-type columns never reach the model, and feature engineering.
- **Training and evaluation** (`test_evaluate_train.py`): threshold choice and an end-to-end training run.
- **API** (`test_api.py`): the service with a fake model and fake logger, covering validation errors, logging, a failing database and health.
- **Prediction log** (`test_db.py`): the batched writer with a fake connection pool. Rows are written in batches of at most 100, a full queue is counted as dropped, a database error is counted without raising, and the queue is written out on shutdown.
- **Integration** (`test_integration.py`): a real trained model through the API.
- **Real database** (one test in `test_db.py`, one in `test_integration.py`): with `TEST_DATABASE_URL` set, these write to a real Postgres and check that the rows arrive. Otherwise they are skipped.

**Load testing.** `scripts/load_test.py` sends concurrent requests (about 5% deliberately invalid) and reports latency percentiles and error rate. Results for both deployments are in [Deployed performance](#deployed-performance).

**CI** (`.github/workflows/ci.yml`) runs the tests on every push, including the database tests against a Postgres service container. It then builds the Docker image and smoke-tests `/health` and `/predict` in the running container.

## Deployment

### Render

1. **Database.** Create a Postgres database, for example a free [Neon](https://neon.tech) project, and copy its connection string.
2. **Web service.** In Render, create a new Web Service from the GitHub repo with the Docker runtime (Render builds the root `Dockerfile`) and the Free instance type.
3. **Environment.** Add `DATABASE_URL` as an environment variable in the Render dashboard. It is never written into the repo or the image.
4. **Health check.** Set the health check path to `/health`.

### Google Cloud Run

The connection string is stored in Secret Manager and read only by the service's own service account.

1. **Database.** Create a Postgres database and copy its connection string, for example a free [Neon](https://neon.tech) or [Supabase](https://supabase.com) project. Cloud SQL also works but is billed hourly.

2. **Project setup** (replace `YOUR_PROJECT`; `northamerica-northeast2` is Toronto):

```bash
PROJECT_ID=YOUR_PROJECT
REGION=northamerica-northeast2
gcloud config set project $PROJECT_ID
gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com cloudbuild.googleapis.com
```

3. **Build and push the image** to Artifact Registry:

```bash
gcloud artifacts repositories create pm --repository-format=docker --location=$REGION
IMAGE=$REGION-docker.pkg.dev/$PROJECT_ID/pm/pm-api:v1
gcloud builds submit --tag $IMAGE          # builds in the cloud; no local Docker needed
```

4. **Service account and secret** (least privilege: the service can read only this secret):

```bash
gcloud iam service-accounts create pm-api --display-name="Predictive maintenance API"
SA=pm-api@$PROJECT_ID.iam.gserviceaccount.com
printf '%s' 'postgresql://USER:PASSWORD@HOST/DB?sslmode=require' | gcloud secrets create pm-database-url --data-file=-
gcloud secrets add-iam-policy-binding pm-database-url --member=serviceAccount:$SA --role=roles/secretmanager.secretAccessor
```

5. **Deploy:**

```bash
gcloud run deploy pm-api --image $IMAGE --region $REGION \
  --service-account $SA \
  --set-secrets DATABASE_URL=pm-database-url:latest \
  --memory 1Gi --min-instances 0 --max-instances 2 \
  --allow-unauthenticated
```

`--allow-unauthenticated` makes the demo public; drop it to require Google sign-in. `--max-instances 2` caps cost.

6. **Measure it:**

```bash
URL=$(gcloud run services describe pm-api --region $REGION --format 'value(status.url)')
curl $URL/health
python scripts/load_test.py --url $URL --requests 500 --concurrency 5
```

Then run `sql/monitoring.sql` against the database, and check Cloud Run's Metrics tab (request count, latency, error rate) and Logs tab (the JSON request lines).

## Limitations

- Synthetic benchmark data with independent rows. Real predictive maintenance works on time series per machine (trends, remaining useful life).
- One model version at a time; no automated retraining, drift alerts or A/B rollout.
- The prediction log stores inputs and outputs only. There are no ground-truth outcomes, so live accuracy can't be measured.
- After an idle period, the first `/health` check once reported the database as "error" while predictions and logging were unaffected. The likely cause is a stale pooled connection after Neon's idle suspend. The planned fix is to check connections before use and log the failure reason.

## Project structure

```
pm/            training: config, data validation, features, models, evaluation, training CLI, EDA
app/           FastAPI service: schemas, model loading, Postgres logging, JSON logging
sql/           prediction table schema and monitoring queries
scripts/       load_test.py (latency and error rate against a running API)
tests/         pytest suite
models/        trained model and metadata (committed, copied into the image)
reports/       results, exploration, SHAP plot and deployment results
```
