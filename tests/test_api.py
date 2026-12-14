"""API tests with a fake model and a fake prediction logger (no real model or database)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model_service import ModelService

GOOD = {
    "type": "M",
    "air_temp_k": 298.1,
    "process_temp_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 108,
}


class FakeModel:
    """Stands in for the sklearn pipeline: returns a fixed probability."""

    def __init__(self, p):
        self.p = p
        self.calls = 0

    def predict_proba(self, X):
        self.calls += 1
        assert list(X.columns)[-1] == "type"  # inputs reach the model in the trained order
        return np.array([[1 - self.p, self.p]])


class FakeLogger:
    def __init__(self, health="ok", fail=False):
        self._health = health
        self.fail = fail
        self.rows = []

    def open(self):
        pass

    def close(self):
        pass

    def health(self):
        return self._health

    def stats(self):
        return {"rows_written": len(self.rows), "rows_dropped": 0, "queue_size": 0}

    def log_prediction(self, *args):
        if self.fail:
            raise RuntimeError("database down")
        self.rows.append(args)


def metadata(features="raw", threshold=0.3):
    return {
        "model_version": "test-v1",
        "threshold": threshold,
        "features": features,
        "training_ranges": {"torque_nm": [3.8, 76.6], "tool_wear_min": [0, 253]},
    }


@pytest.fixture
def make_client():
    def _make(p=0.8, features="raw", logger=None):
        service = ModelService(FakeModel(p), metadata(features))
        logger = logger or FakeLogger()
        client = TestClient(create_app(model_service=service, prediction_logger=logger))
        return client, service, logger

    return _make


def test_predict_returns_probability_and_decision(make_client):
    client, _, logger = make_client(p=0.8)
    with client:
        r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert body["failure_probability"] == 0.8
    assert body["predicted_failure"] is True
    assert body["threshold"] == 0.3
    assert body["model_version"] == "test-v1"
    assert body["out_of_training_range"] == []
    assert r.headers["x-request-id"] == body["request_id"]


def test_below_threshold_is_not_a_failure(make_client):
    client, _, _ = make_client(p=0.1)
    with client:
        assert client.post("/predict", json=GOOD).json()["predicted_failure"] is False


def test_engineered_model_gets_engineered_features(make_client):
    client, service, _ = make_client(features="engineered")
    with client:
        assert client.post("/predict", json=GOOD).status_code == 200
    assert service.model.calls == 1


def test_prediction_is_logged(make_client):
    client, _, logger = make_client(p=0.8)
    with client:
        r = client.post("/predict", json=GOOD, headers={"x-request-id": "abc123"})
    assert r.status_code == 200
    (row,) = logger.rows
    request_id, version, inputs, probability, predicted, threshold, latency_ms = row
    assert request_id == "abc123" and version == "test-v1"
    assert inputs == GOOD and probability == 0.8 and predicted is True
    assert latency_ms >= 0


def test_database_failure_does_not_fail_the_request(make_client):
    from app.db import PredictionLogger

    # A real logger pointed at nothing: the write fails inside, the response still succeeds.
    broken = PredictionLogger("postgresql://nobody@127.0.0.1:1/none", retry_delay=0)
    broken.pool = _BrokenPool()
    client, _, _ = make_client(logger=_NoOpen(broken))
    with client:
        r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert broken.stats() == {"rows_written": 0, "rows_dropped": 1, "queue_size": 0}


class _BrokenPool:
    def connection(self, timeout=None):
        raise RuntimeError("connection refused")

    def close(self):
        pass


class _NoOpen:
    """Wraps a real PredictionLogger but skips opening a pool at startup (the writer still runs)."""

    def __init__(self, inner):
        self.inner = inner

    def open(self):
        self.inner.start()

    def close(self):
        self.inner.close()

    def health(self):
        return self.inner.health()

    def stats(self):
        return self.inner.stats()

    def log_prediction(self, *args):
        return self.inner.log_prediction(*args)


@pytest.mark.parametrize(
    "change",
    [
        {"type": "X"},
        {"rotational_speed_rpm": -5},
        {"torque_nm": 999},
        {"process_temp_k": 290.0},  # below air temperature
        {"unexpected": 1},
    ],
)
def test_invalid_input_is_rejected(make_client, change):
    client, service, logger = make_client()
    with client:
        r = client.post("/predict", json={**GOOD, **change})
    assert r.status_code == 422
    assert service.model.calls == 0 and logger.rows == []


def test_missing_field_is_rejected(make_client):
    client, _, _ = make_client()
    body = dict(GOOD)
    body.pop("torque_nm")
    with client:
        assert client.post("/predict", json=body).status_code == 422


def test_out_of_training_range_is_flagged(make_client):
    client, _, _ = make_client()
    with client:
        body = client.post("/predict", json={**GOOD, "torque_nm": 95.0}).json()
    assert body["out_of_training_range"] == ["torque_nm"]


def test_health_ok(make_client):
    client, _, _ = make_client()
    with client:
        r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "model_version": "test-v1",
        "database": "ok",
        "rows_written": 0,
        "rows_dropped": 0,
        "queue_size": 0,
    }


def test_health_without_model_is_503(monkeypatch):
    monkeypatch.setenv("MODEL_DIR", "/nonexistent")
    client = TestClient(create_app(prediction_logger=FakeLogger(health="disabled")))
    with client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=GOOD).status_code == 503
