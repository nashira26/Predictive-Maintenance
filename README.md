# Predictive Maintenance: machine-failure prediction service

An end-to-end ML deployment project: a classifier that predicts machine failure from milling-machine readings, served as a validated REST API that logs every prediction to PostgreSQL for monitoring, packaged with Docker and deployed to Google Cloud Run.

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
| XGBoost | 0.757 ± 0.030 | 0.862 ± 0.036 |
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
- XGBoost and LightGBM are effectively tied; LightGBM was selected by the rule (highest mean PR-AUC), not because it is clearly better.
- The engineered features (temperature difference, power, tool strain) add about 0.10 PR-AUC. Part of that gain comes from how this synthetic dataset was generated: its failure rules are defined on very similar quantities, so real data would likely show a smaller gain.
- **Which failures are missed** (failure-type flags used for this analysis only, never as inputs): heat dissipation 29 of 29 caught, overstrain 16 of 16, power 12 of 13, but tool wear only 2 of 10, and 0 of the 2 failures with no recorded type. According to the dataset description, tool wear failures happen at a random point between 200 and 240 minutes of tool wear, so a single snapshot of readings can say "the tool is in the risky range" but not "it fails now". Catching those would need time-series data or a maintenance rule (replace tools before 200 minutes) rather than a better classifier.
- The test set has only 68 failures, so these numbers carry real uncertainty (one more or fewer missed failure moves recall by about 1.5 points).
- SHAP shows high tool wear, low rotational speed, high torque and a small temperature difference pushing predictions towards failure, consistent with how the failure types are defined.

**Service** (local run with uvicorn and a Postgres log, 500 requests, 5 concurrent, about 5% deliberately invalid): 0 errors, all invalid inputs rejected with 422, request latency p50 49 ms and p95 65 ms. Cloud Run figures go in the next section after deployment.

Full tables: [`reports/results.md`](reports/results.md) · exploration: [`reports/eda.md`](reports/eda.md) · SHAP plot: [`reports/shap_summary.png`](reports/shap_summary.png)

## How it works

```mermaid
flowchart LR
  subgraph Training [Training, offline]
    D[(ai4i2020.csv)] --> V[Validate schema and ranges]
    V --> CV[5-fold CV: 3 models x 2 feature sets]
    CV --> T[Pick best by PR-AUC, choose threshold]
    T --> E[Evaluate once on held-out 20%]
    E --> M[models/model.joblib + metadata.json]
    CV -.-> ML[(MLflow)]
    E -.-> ML
  end
  subgraph Serving [Serving, Cloud Run]
    C[Client] -->|POST /predict| A[FastAPI: validate input]
    A --> P[Model: probability + decision]
    P --> C
    P -.->|background write| PG[(PostgreSQL prediction log)]
    A -.-> L[JSON logs to Cloud Logging]
  end
  M --> P
  SM[Secret Manager: DATABASE_URL] --> A
```

**Training** (`pm/`)
- `data.py` loads the CSV and validates it: required columns, no missing values, known product types, physically plausible ranges, 0/1 labels, process temperature not below air temperature. It reports (but keeps) rows where the label disagrees with the failure-mode flags, a known quirk of the published data.
- `features.py` adds three physics-based features from the readings only: temperature difference, mechanical power (torque x angular speed) and tool strain (tool wear x torque).
- `train.py` holds out 20% as a test set (stratified), then compares logistic regression, XGBoost and LightGBM on raw and engineered features with stratified 5-fold cross-validation. Class imbalance is handled with class weights. The best combination by mean PR-AUC is refitted and evaluated once on the test set. Every run is tracked in MLflow; SHAP explains the final model.

**Serving** (`app/`)
- `POST /predict`: Pydantic validation (product type, ranges, process temperature not below air temperature, no unknown fields); returns the failure probability, the decision at the saved threshold, the model version and any inputs outside the training range.
- `GET /health`: model loaded and version, database status. Returns 503 if the model isn't loaded.
- Every request is logged as one JSON line (request ID, path, status, latency). Every prediction is written to PostgreSQL after the response is sent, so the database never slows a prediction down, and a database failure never fails a request.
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

Tests use a small generated frame with the AI4I columns (`tests/conftest.py`), so they don't need the real data. They cover data validation, leakage, features, threshold choice, an end-to-end training run, the API with a fake model and fake logger (validation errors, logging, a failing database, health), and a real model through the API. With `TEST_DATABASE_URL` set, one more test writes to a real Postgres; CI runs it against a Postgres service container.

CI (`.github/workflows/ci.yml`) runs the tests on every push, then builds the Docker image and smoke-tests `/health` and `/predict` in the running container.

## Deploy to Google Cloud Run

The model is trained locally and copied into the image (`models/` is committed). The database connection string is stored in Secret Manager and read only by the service's own service account.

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

### Deployed results

_Fill in after deploying: the service URL, the `load_test.py` output against Cloud Run (p50/p95 latency, error rate), a cold-start time, and a screenshot of the monitoring queries or Cloud Run metrics in `reports/`._

## Limitations

- Synthetic benchmark data with independent rows; real predictive maintenance works on time series per machine (trends, remaining useful life).
- One model version at a time; no automated retraining, drift alerts or A/B rollout.
- The prediction log stores inputs and outputs only; there are no ground-truth outcomes to measure live accuracy.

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
