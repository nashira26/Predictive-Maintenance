"""Prediction log in PostgreSQL.

Every successful prediction is stored with its inputs, output, model version and
latency, so the service can be monitored with plain SQL (see sql/monitoring.sql).

The connection string comes from DATABASE_URL (any Postgres: local Docker, Neon,
Supabase or Cloud SQL). If it isn't set, logging is disabled and the API still works.
A database failure never fails a prediction: it is logged and the request succeeds.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger("app.db")

SCHEMA = (Path(__file__).resolve().parent.parent / "sql" / "schema.sql").read_text()

INSERT = """
INSERT INTO predictions
    (request_id, model_version, inputs, failure_probability, predicted_failure, threshold, latency_ms)
VALUES (%s, %s, %s::jsonb, %s, %s, %s, %s)
"""


class PredictionLogger:
    def __init__(self, database_url: str | None):
        self.database_url = database_url
        self.pool = None

    @property
    def enabled(self) -> bool:
        return bool(self.database_url)

    def open(self) -> None:
        if not self.enabled:
            log.info("DATABASE_URL not set: prediction logging disabled")
            return
        from psycopg_pool import ConnectionPool

        self.pool = ConnectionPool(self.database_url, min_size=1, max_size=4, open=False, timeout=5)
        try:
            self.pool.open(wait=True, timeout=10)
            with self.pool.connection() as conn:
                conn.execute(SCHEMA)
            log.info("prediction logging enabled")
        except Exception as exc:
            log.error("could not prepare the predictions table: %s", exc)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()

    def health(self) -> str:
        if not self.enabled:
            return "disabled"
        try:
            with self.pool.connection(timeout=2) as conn:
                conn.execute("SELECT 1")
            return "ok"
        except Exception:
            return "error"

    def log_prediction(
        self,
        request_id: str,
        model_version: str,
        inputs: dict,
        probability: float,
        predicted: bool,
        threshold: float,
        latency_ms: float,
    ) -> None:
        if not self.enabled or self.pool is None:
            return
        try:
            with self.pool.connection(timeout=2) as conn:
                conn.execute(
                    INSERT,
                    (request_id, model_version, json.dumps(inputs), probability, predicted, threshold, latency_ms),
                )
        except Exception as exc:
            log.error("prediction log write failed: %s", exc, extra={"request_id": request_id})
