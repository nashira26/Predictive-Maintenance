"""Prediction log in PostgreSQL.

Every successful prediction is stored with its inputs, output, model version and
latency, so the service can be monitored with plain SQL (see sql/monitoring.sql).

The connection string comes from DATABASE_URL (any Postgres: local Docker, Neon,
Supabase or Cloud SQL). If it isn't set, logging is disabled and the API still works.

Writes are batched: a request only puts its row on a bounded in-memory queue, and one
writer thread inserts the rows in batches (up to `batch_size` rows, or whatever has
arrived after `flush_interval` seconds) with a single executemany per transaction.
A database failure never fails a prediction: lost rows are logged and counted in
`rows_dropped`, which GET /health reports.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("app.db")

SCHEMA = (Path(__file__).resolve().parent.parent / "sql" / "schema.sql").read_text()

INSERT = """
INSERT INTO predictions
    (created_at, request_id, model_version, inputs, failure_probability, predicted_failure, threshold, latency_ms)
VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s, %s)
"""

POLL_SECONDS = 0.1  # how often the writer checks for shutdown while waiting for rows


class PredictionLogger:
    def __init__(
        self,
        database_url: str | None,
        queue_size: int = 10_000,
        batch_size: int = 100,
        flush_interval: float = 1.0,
        retry_delay: float = 0.5,
        connect_timeout: float = 5.0,
    ):
        self.database_url = database_url
        self.pool = None
        self.queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.retry_delay = retry_delay
        self.connect_timeout = connect_timeout
        self.rows_written = 0
        self.rows_dropped = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.database_url)

    # --- lifecycle -------------------------------------------------------------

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
        self.start()

    def start(self) -> None:
        """Start the writer thread (open() calls this; tests call it with a fake pool)."""
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="prediction-log-writer", daemon=True)
        self._thread.start()

    def close(self, timeout: float = 30.0) -> None:
        """Stop accepting rows, write everything still queued, then close the pool."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout)
            if self._thread.is_alive():
                log.warning("prediction log writer did not finish; %d rows still queued", self.queue.qsize())
            self._thread = None
        if self.pool is not None:
            self.pool.close()

    # --- request path ----------------------------------------------------------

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
        """Queue one row and return immediately. Never raises."""
        if self._thread is None or self._stop.is_set():
            return
        try:
            row = (
                datetime.now(timezone.utc),
                request_id,
                model_version,
                json.dumps(inputs),
                probability,
                predicted,
                threshold,
                latency_ms,
            )
            self.queue.put_nowait(row)
        except queue.Full:
            self._count_dropped(1)
            log.warning("prediction log queue full, row dropped", extra={"request_id": request_id})
        except Exception as exc:
            self._count_dropped(1)
            log.error("could not queue prediction log row: %s", exc, extra={"request_id": request_id})

    # --- monitoring ------------------------------------------------------------

    def health(self) -> str:
        if not self.enabled:
            return "disabled"
        try:
            with self.pool.connection(timeout=2) as conn:
                conn.execute("SELECT 1")
            return "ok"
        except Exception:
            return "error"

    def stats(self) -> dict:
        with self._lock:
            return {
                "rows_written": self.rows_written,
                "rows_dropped": self.rows_dropped,
                "queue_size": self.queue.qsize(),
            }

    # --- writer thread ---------------------------------------------------------

    def _count_dropped(self, n: int) -> None:
        with self._lock:
            self.rows_dropped += n

    def _next_batch(self) -> list:
        """Collect up to batch_size rows, waiting at most flush_interval. On shutdown, don't wait."""
        batch: list = []
        deadline = time.monotonic() + self.flush_interval
        while len(batch) < self.batch_size:
            try:
                if self._stop.is_set():
                    batch.append(self.queue.get_nowait())
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                batch.append(self.queue.get(timeout=min(remaining, POLL_SECONDS)))
            except queue.Empty:
                if self._stop.is_set():
                    break
        return batch

    def _write(self, batch: list) -> None:
        last_error: Exception | None = None
        for attempt in (1, 2):
            try:
                with self.pool.connection(timeout=self.connect_timeout) as conn:  # one transaction
                    with conn.cursor() as cur:
                        cur.executemany(INSERT, batch)
                with self._lock:
                    self.rows_written += len(batch)
                return
            except Exception as exc:
                last_error = exc
                if attempt == 1:
                    log.warning("prediction log batch of %d rows failed, retrying: %s", len(batch), exc)
                    time.sleep(self.retry_delay)
        self._count_dropped(len(batch))
        log.error("prediction log batch write failed, %d rows dropped: %s", len(batch), last_error)

    def _run(self) -> None:
        while True:
            try:
                batch = self._next_batch()
                if batch:
                    self._write(batch)
                elif self._stop.is_set():
                    return
            except Exception as exc:  # keep the writer alive whatever happens
                log.error("prediction log writer error: %s", exc)
