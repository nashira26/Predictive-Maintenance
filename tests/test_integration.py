"""Integration tests with real pieces: a model trained on fixture data, and (if available)
a real PostgreSQL database.

The database test runs only when TEST_DATABASE_URL is set (CI starts a Postgres service).
"""

import os

import pytest
from fastapi.testclient import TestClient

from app.db import PredictionLogger
from app.main import create_app
from app.model_service import ModelService
from pm import train

GOOD = {
    "type": "L",
    "air_temp_k": 300.0,
    "process_temp_k": 310.0,
    "rotational_speed_rpm": 1400,
    "torque_nm": 55.0,
    "tool_wear_min": 210,
}


@pytest.fixture(scope="module")
def trained_dir(tmp_path_factory):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from conftest import make_ai4i_like

    d = tmp_path_factory.mktemp("trained")
    csv = d / "ai4i2020.csv"
    make_ai4i_like(800, seed=3).to_csv(csv, index=False)
    train.main([
        "--data", str(csv), "--models-dir", str(d / "models"), "--reports-dir", str(d / "reports"),
        "--folds", "3", "--fast", "--no-mlflow", "--no-shap",
    ])
    return d / "models"


def test_real_model_through_the_api(trained_dir):
    service = ModelService.load(trained_dir)

    class NoDb(PredictionLogger):
        def __init__(self):
            super().__init__(None)

    with TestClient(create_app(model_service=service, prediction_logger=NoDb())) as client:
        r = client.post("/predict", json=GOOD)
        assert r.status_code == 200
        p = r.json()["failure_probability"]
        assert 0.0 <= p <= 1.0
        assert client.get("/health").json()["database"] == "disabled"


@pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL not set")
def test_prediction_is_written_to_postgres(trained_dir):
    import psycopg

    url = os.environ["TEST_DATABASE_URL"]
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS predictions")

    service = ModelService.load(trained_dir)
    logger = PredictionLogger(url)
    with TestClient(create_app(model_service=service, prediction_logger=logger)) as client:
        assert client.get("/health").json()["database"] == "ok"
        r = client.post("/predict", json=GOOD, headers={"x-request-id": "it-1"})
        assert r.status_code == 200

    with psycopg.connect(url) as conn:
        row = conn.execute(
            "SELECT request_id, model_version, inputs->>'type', failure_probability, latency_ms FROM predictions"
        ).fetchone()
    assert row[0] == "it-1"
    assert row[1] == service.version
    assert row[2] == "L"
    assert abs(row[3] - r.json()["failure_probability"]) < 1e-3
    assert row[4] >= 0
