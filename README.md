# Predictive Maintenance: machine-failure prediction service

An end-to-end ML deployment project: a classifier that predicts machine failure from milling-machine readings, served as a validated REST API that logs every prediction to PostgreSQL for monitoring, packaged with Docker and deployed twice from the same image: on Render (free tier) and on Google Cloud Run (Toronto). Both deployments log to the same Neon PostgreSQL database.

It is a learning project on a public synthetic benchmark, not a production MLOps system.

## The problem

Factories lose time and money when machines break down unexpectedly. Maintenance is usually done after a failure or on a fixed schedule. Predictive maintenance uses sensor readings to estimate which machines are likely to fail soon, so they can be inspected first.

Maintenance-management software (work orders, assets, sites) records what happens after a failure. This project builds the piece such software would add: a service that flags likely failures from readings, so a work order can be raised before the breakdown.

## Dataset

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI, CC BY 4.0): 10,000 rows of synthetic data modelled on a real milling process. Inputs: product type (L/M/H), air and process temperature, rotational speed, torque, tool wear. Label: `Machine failure`. Real deployments would use time-series sensor data from the actual machines.

Three things about this data shape the whole project:

1. **Failures are rare** (3.39%). Predicting "no failure" every time is 96.6% accurate and catches nothing, so models are judged on **PR-AUC, recall and precision for the failure class**, never accuracy.
2. **Leakage.** The dataset includes five columns naming the failure type (tool wear, heat dissipation, power, overstrain, random). They are only known after a failure and almost define the label, so they are removed from the inputs, along with the row and product IDs. A test checks this (`tests/test_data.py`).
3. **A missed failure costs more than a false alarm.** The decision threshold is chosen to maximise F2, which weights recall twice as much as precision.

## Results

Trained on the real AI4I 2020 file (10,000 rows, 339 failures, 3.39%). 20% (2,000 rows, 68 failures) was held out as a test set and used once.

**Model comparison** (stratified 5-fold cross-validation on the other 80%, PR-AUC, mean ± sd):

| Model | Raw features | + engineered features |
| --- | --- | --- |
| Logistic regression | 0.441 ± 0.030 | 0.459 ± 0.042 |
| XGBoost | 0.750 ± 0.036 | 0.865 ± 0.032 |
| LightGBM | 0.769 ± 0.039 | **0.862 ± 0.028** (selected) |

**Test set** (LightGBM with engineered features, threshold 0.617 chosen on training data):

| Metric | Model | Always "no failure" |
| --- | --- | --- |
| PR-AUC | **0.904** | 0.034 |
| Recall (failures caught) | **0.838** (57 of 68) | 0 |
| Precision (alerts that were real) | **0.919** (5 false alarms) | n/a |
| ROC-AUC | 0.985 | 0.5 |
| Accuracy (not used to choose) | 0.992 | 0.966 |

**What the results say**

- Tree models beat logistic regression by a wide margin: failures depend on combinations of conditions (for example low speed together with a small temperature gap), which trees capture and a linear model doesn't.
- XGBoost and LightGBM are effectively tied (0.865 vs 0.862 mean PR-AUC, well within one standard deviation); LightGBM is fixed with `--model lightgbm` for reproducibility (see [Design decisions](#design-decisions)), not because it is clearly better.
- The engineered features (temperature difference, power, tool strain) add about 0.10 PR-AUC. Part of that gain comes from how this synthetic dataset was generated: its failure rules are defined on very similar quantities, so real data would likely show a smaller gain.
- **Which failures are missed** (failure-type flags used for this analysis only, never as inputs): heat dissipation 29 of 29 caught, overstrain 16 of 16, power 12 of 13, but tool wear only 2 of 10, and 0 of the 2 failures with no recorded type. According to the dataset description, tool wear failures happen at a random point between 200 and 240 minutes of tool wear, so a single snapshot of readings can say "the tool is in the risky range" but not "it fails now". Catching those would need time-series data or a maintenance rule (replace tools before 200 minutes) rather than a better classifier.
- The test set has only 68 failures, so these numbers carry real uncertainty (one more or fewer missed failure moves recall by about 1.5 points).
- SHAP shows high tool wear, low rotational speed, high torque and a small temperature difference pushing predictions towards failure, consistent with how the failure types are defined.

**Service:** load-test figures for both deployments are in [Live deployments](#live-deployments).

Full tables: [`reports/results.md`](reports/results.md) · exploration: [`reports/eda.md`](reports/eda.md) · SHAP plot: [`reports/shap_summary.png`](reports/shap_summary.png)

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

**Training** (`pm/`)
- `data.py` loads the CSV and validates it: required columns, no missing values, known product types, physically plausible ranges, 0/1 labels, process temperature not below air temperature. It reports (but keeps) rows where the label disagrees with the failure-mode flags, a known quirk of the published data.
- `features.py` adds three physics-based features from the readings only: temperature difference, mechanical power (torque x angular speed) and tool strain (tool wear x torque).
- `train.py` holds out 20% as a test set (stratified), then compares logistic regression, XGBoost and LightGBM on raw and engineered features with stratified 5-fold cross-validation. Class imbalance is handled with class weights. The combination with the best mean CV PR-AUC is used unless `--model` (with `--features`, default engineered) names one; it is refitted and evaluated once on the test set. The deployed model was fixed with `--model lightgbm` because LightGBM and XGBoost tied in CV (see [Design decisions](#design-decisions)). Every run is tracked in MLflow; SHAP explains the final model.

**Serving** (`app/`)
- `POST /predict`: Pydantic validation (product type, ranges, process temperature not below air temperature, no unknown fields); returns the failure probability, the decision at the saved threshold, the model version and any inputs outside the training range.
- `GET /health`: model loaded and version, database status, and prediction-log counters (`rows_written`, `rows_dropped`, `queue_size` since startup). Returns 503 if the model isn't loaded.
- Every request is logged as one JSON line (request ID, path, status, latency).
- Every prediction is logged to PostgreSQL in batches (`app/db.py`). The request only puts the row on a bounded in-memory queue (10,000 rows); one writer thread inserts up to 100 rows at a time, or whatever has arrived after 1 s, with a single `executemany` in one transaction. A failed batch is retried once, then logged and counted as dropped; a full queue drops the row and counts it. On shutdown the queue is written out before the service stops. The database never slows a prediction down, and a database failure never fails a request.
- `sql/monitoring.sql`: requests per hour, p50/p95 latency, flagged-failure rate by model version, daily input averages (drift check), highest-risk requests.

## Run it locally

Requires Python 3.12+.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m pm.train --download        # downloads the data, trains, saves models/ and reports/
python -m pm.train --model lightgbm  # the deployed model: LightGBM and XGBoost tie in CV (see below)
python -m pm.eda                     # writes reports/eda.md
mlflow ui --backend-store-uri sqlite:///mlflow.db     # browse the runs at http://localhost:5000

uvicorn app.main:app --reload        # API at http://localhost:8000/docs
```

With a local Postgres log (Docker):

```bash
docker compose up --build
curl localhost:8080/health
curl -X POST localhost:8080/predict -H "content-type: application/json" \
  -d '{"type":"M","air_temp_k":298.1,"process_temp_k":308.6,"rotational_speed_rpm":1551,"torque_nm":42.8,"tool_wear_min":108}'
python scripts/load_test.py --url http://localhost:8080 --requests 200
```

## Tests

```bash
pytest -q
```

Tests use a small generated frame with the AI4I columns (`tests/conftest.py`), so they don't need the real data. The 36 tests cover data validation, leakage, features, threshold choice, an end-to-end training run, the API with a fake model and fake logger (validation errors, logging, a failing database, health), a real model through the API, and the batched prediction-log writer with a fake connection pool (rows written in batches of at most 100, a full queue counted as dropped, a database error counted without raising, the queue flushed on shutdown). With `TEST_DATABASE_URL` set, two tests write to a real Postgres; CI runs them against a Postgres service container.

CI (`.github/workflows/ci.yml`) runs the tests on every push, then builds the Docker image and smoke-tests `/health` and `/predict` in the running container.

## Live deployments

The same image runs in two places, and both log to the same Neon database:

- **Render** (free tier): https://predictive-maintenance-xyr4.onrender.com ([`/docs`](https://predictive-maintenance-xyr4.onrender.com/docs) · [`/health`](https://predictive-maintenance-xyr4.onrender.com/health))
- **Google Cloud Run** (northamerica-northeast2, Toronto; 1 vCPU, 1 GiB): https://pm-api-285367623589.northamerica-northeast2.run.app ([`/docs`](https://pm-api-285367623589.northamerica-northeast2.run.app/docs) · [`/health`](https://pm-api-285367623589.northamerica-northeast2.run.app/health))

Same load test on both, 2026-12-14, from a laptop in Toronto (`scripts/load_test.py`, 500 requests, 5 concurrent, about 5% deliberately invalid):

| Measure | Render (free tier) | Cloud Run (Toronto) |
| --- | --- | --- |
| End-to-end latency p50 / p95 | 404.9 / 601.0 ms | 68.7 / 86.3 ms |
| Model-only latency p50 / p95 (prediction log) | 106.77 / 298.89 ms | 15.46 / 35.17 ms |
| Errors | 0 of 500 | 0 of 500 |
| Rows logged / dropped | 480 / 0 | 480 / 0 |

Model-only latency excludes the network and is about 7 times lower on Cloud Run, which points to CPU: Render's free tier gives a small CPU share, while the Cloud Run service has a full vCPU. In each run the 480 logged rows are the 479 successful timed requests plus the script's one warm-up prediction; since both services share one table, runs are separated by time window.

Full results: [`reports/deployed_render.md`](reports/deployed_render.md) · [`reports/deployed_cloudrun.md`](reports/deployed_cloudrun.md)

## Deploy to Render

One live service runs on Render's free tier, built from the repo's `Dockerfile`. The model is trained locally and copied into the image (`models/` is committed).

1. **Database.** Create a Postgres database, for example a free [Neon](https://neon.tech) project, and copy its connection string. The API creates the `predictions` table on startup.
2. **Web service.** In Render, create a new Web Service from the GitHub repo with the Docker runtime (Render builds the root `Dockerfile`) and the Free instance type.
3. **Environment.** Add `DATABASE_URL` as an environment variable in the Render dashboard. It is never written into the repo or the image.
4. **Health check.** Set the health check path to `/health`.

### Render results

Measured on 2026-12-14 (load test started 15:17:53 UTC, after the logging fix) with `python scripts/load_test.py --url https://predictive-maintenance-xyr4.onrender.com --requests 500` (5 concurrent, about 5% deliberately invalid):

| Measure | Value |
| --- | --- |
| Requests | 500 |
| Errors | 0 (0.00%) |
| Invalid inputs rejected with 422 | 21 |
| Request latency p50 | 405 ms |
| Request latency p95 | 601 ms |
| Request latency max | 1104 ms |
| Model-only latency p50 / p95 (prediction log, 480 rows) | 106.77 ms / 298.89 ms |
| Prediction log rows written / dropped | 480 / 0 |
| Cold start (first `GET /health` after 20+ min idle) | 47.5 s |

Request latency is measured from a laptop in Toronto, so it includes the network round trip, on Render's free tier (a small CPU share). Model-only latency is the time inside the service, from `sql/monitoring.sql` query 2 restricted to this run. The free tier sleeps after 15 minutes idle, so the first request after that takes about 45-50 s. The 480 logged rows are the 479 successful timed requests plus the script's one warm-up prediction.

**Logging fix, before / after** (same test): before, 411 rows reached Neon for 479 successful predictions (about 14% lost, `couldn't get a connection after 2.00 sec` in the Render logs); after batching the writes, 480 of 480 predictions were logged and `rows_dropped` is 0. See [Design decisions](#design-decisions).

Screenshot: the model-only latency query in Neon, [`reports/monitoring.png`](reports/monitoring.png). Both runs in full: [`reports/deployed_render.md`](reports/deployed_render.md).

## Deploy to Google Cloud Run

The second live service runs on Cloud Run in northamerica-northeast2 (Toronto), from the same image. The model is trained locally and copied into the image (`models/` is committed). The database connection string is stored in Secret Manager and read only by the service's own service account.

1. **Database.** Create a Postgres database and copy its connection string, for example a free [Neon](https://neon.tech) or [Supabase](https://supabase.com) project (Cloud SQL also works but is billed hourly). The API creates the `predictions` table on startup.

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

### Cloud Run results

Measured on 2026-12-14 (load test started 16:58:43 UTC) with `python scripts/load_test.py --url https://pm-api-285367623589.northamerica-northeast2.run.app --requests 500` (5 concurrent, about 5% deliberately invalid), from a laptop in Toronto:

| Measure | Value |
| --- | --- |
| Requests | 500 |
| Errors | 0 (0.00%) |
| Invalid inputs rejected with 422 | 21 |
| Request latency p50 | 68.7 ms |
| Request latency p95 | 86.3 ms |
| Request latency max | 130.1 ms |
| Model-only latency p50 / p95 (prediction log, 480 rows) | 15.46 ms / 35.17 ms |
| Prediction log rows written / dropped | 480 / 0 |
| Cold start | not measured |

Screenshot: Cloud Run metrics during the test, [`reports/cloudrun_metrics.png`](reports/cloudrun_metrics.png). Full output: [`reports/deployed_cloudrun.md`](reports/deployed_cloudrun.md).

## Design decisions

**Metrics: PR-AUC, recall and precision, not accuracy.** Only 3.4% of rows are failures, so a model that always predicts "no failure" is 96.6% accurate and catches nothing. Models are compared on PR-AUC and judged on recall and precision for the failure class. The cost is that these numbers are noisier than accuracy, because they rest on few positive cases (68 in the test set).

**Failure-type columns excluded.** The five failure-type columns (TWF, HDF, PWF, OSF, RNF) are only known after a failure and almost define the label, so using them would leak the answer. They are dropped from the inputs, and a test checks this. They are kept only to analyse which kinds of failure the model misses.

**F2 threshold on out-of-fold predictions.** A missed failure costs more than a false alarm, so the decision threshold maximises F2, which weights recall twice as much as precision. It is chosen on out-of-fold predictions from the training data (0.617), never on the test set. The trade-off is more false alarms than a threshold tuned for F1 or precision would give.

**LightGBM fixed with `--model`.** LightGBM and XGBoost tie in cross-validation (0.862 vs 0.865 PR-AUC, within one standard deviation), and the automatic pick flipped between Windows and Linux runs. The model is therefore fixed with `--model lightgbm` so training is reproducible; this was decided from the CV results alone, without looking at test results. The cost is that the choice is a convention, not evidence that LightGBM is better.

**Prediction logging off the request path, in batches.** The first version wrote each prediction with its own `INSERT` in a background task, from a pool of 4 connections with a 2 s wait. In the Render load test 479 predictions succeeded but only 411 rows reached Neon (about 14% lost), and the Render logs showed `prediction log write failed: couldn't get a connection after 2.00 sec`. Now a request only queues its row, and one writer thread inserts batches of up to 100 rows (or every 1 s) in a single transaction, so it needs one connection instead of one per prediction. After the change the same test logged 480 of 480 predictions (479 timed plus one warm-up) with 0 dropped. The trade-off is that rows are still lost if the queue fills (10,000 rows), a batch fails twice, or the instance is killed before the queue is flushed; these losses are counted in `rows_dropped` on `GET /health` rather than hidden, and the client is not told.

**Render free tier.** It was chosen because it needs no payment card. The cost is cold starts (about 47 s after 15 minutes idle) and a small CPU share, which shows in the deployed latency.

**Tool-wear failures are mostly missed.** Only 2 of 10 tool-wear failures in the test set are caught. In this dataset they occur at a random point between 200 and 240 minutes of tool wear, so a single reading can show the tool is in the risky range but not when it will fail. Catching them would need time-series data or a maintenance rule (replace tools before 200 minutes), not a better classifier.

## Limitations

- Synthetic benchmark data with independent rows; real predictive maintenance works on time series per machine (trends, remaining useful life).
- One model version at a time; no automated retraining, drift alerts or A/B rollout.
- The prediction log stores inputs and outputs only; there are no ground-truth outcomes to measure live accuracy.
- After an idle period, the first `/health` check once reported the database as "error" while predictions and logging were unaffected; the likely cause is a stale pooled connection after Neon's idle suspend. Not yet fixed: the planned fix is connection checks before use and logging the failure reason.

## Project structure

```
pm/            training code: config, data validation, features, models, evaluation, training CLI, EDA
app/           FastAPI service: schemas, model loading, Postgres logging, JSON logging
sql/           prediction table schema and monitoring queries
scripts/       load_test.py (latency and error rate against a running API)
tests/         pytest suite
models/        trained model and metadata (committed, copied into the image)
reports/       results, exploration and SHAP outputs
```
