"""Batched prediction log (app/db.py): queueing, batch writes, drops, errors and shutdown.

Uses a fake connection pool; the last test uses a real PostgreSQL when TEST_DATABASE_URL is set.
"""

import os
import threading
import time
from contextlib import contextmanager

import pytest

from app.db import PredictionLogger

INPUTS = {
    "type": "M",
    "air_temp_k": 298.1,
    "process_temp_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 108,
}


def log_rows(logger, n, prefix="r"):
    for i in range(n):
        logger.log_prediction(f"{prefix}{i}", "test-v1", INPUTS, 0.5, False, 0.617, 1.0)


class FakeCursor:
    def __init__(self, pool):
        self.pool = pool

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def executemany(self, sql, rows):
        rows = list(rows)
        self.pool.batches.append(len(rows))
        self.pool.rows.extend(rows)


class FakeConn:
    def __init__(self, pool):
        self.pool = pool

    def cursor(self):
        return FakeCursor(self.pool)


class FakePool:
    """Records executemany batches. `fail` makes every connection fail; `gate` blocks writes."""

    def __init__(self, fail=False, gate=None):
        self.fail = fail
        self.gate = gate
        self.entered = threading.Event()
        self.batches = []
        self.rows = []
        self.closed = False

    @contextmanager
    def connection(self, timeout=None):
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(10)
        if self.fail:
            raise RuntimeError("database down")
        yield FakeConn(self)

    def close(self):
        self.closed = True


def make_logger(pool, **kwargs):
    logger = PredictionLogger("postgresql://fake", retry_delay=0, **kwargs)
    logger.pool = pool
    logger.start()
    return logger


def test_all_queued_rows_are_written_in_batches():
    pool = FakePool()
    logger = make_logger(pool, batch_size=100, flush_interval=0.05)
    log_rows(logger, 250)
    logger.close()
    assert len(pool.rows) == 250
    assert [r[1] for r in pool.rows] == [f"r{i}" for i in range(250)]
    assert max(pool.batches) <= 100
    assert logger.stats() == {"rows_written": 250, "rows_dropped": 0, "queue_size": 0}
    assert pool.closed


def test_full_queue_drops_rows_and_counts_them():
    gate = threading.Event()
    pool = FakePool(gate=gate)
    logger = make_logger(pool, queue_size=5, batch_size=100, flush_interval=0.05)
    log_rows(logger, 1, prefix="first")
    assert pool.entered.wait(5)  # the writer holds the first row and is stuck on the database
    log_rows(logger, 8)  # 5 fit in the queue, 3 are dropped
    assert logger.stats() == {"rows_written": 0, "rows_dropped": 3, "queue_size": 5}
    gate.set()
    logger.close()
    assert logger.stats() == {"rows_written": 6, "rows_dropped": 3, "queue_size": 0}


def test_database_error_does_not_raise_and_is_counted():
    pool = FakePool(fail=True)
    logger = make_logger(pool, batch_size=100, flush_interval=0.05)
    log_rows(logger, 10)  # must not raise
    logger.close()
    assert logger.stats() == {"rows_written": 0, "rows_dropped": 10, "queue_size": 0}


def test_shutdown_flushes_the_queue():
    pool = FakePool()
    # A long flush interval: without the shutdown flush these rows would still be waiting.
    logger = make_logger(pool, batch_size=100, flush_interval=60)
    log_rows(logger, 30)
    start = time.monotonic()
    logger.close()
    assert time.monotonic() - start < 5
    assert len(pool.rows) == 30
    assert logger.stats() == {"rows_written": 30, "rows_dropped": 0, "queue_size": 0}


def test_no_database_url_means_logging_off():
    logger = PredictionLogger(None)
    logger.open()
    log_rows(logger, 3)
    assert logger.health() == "disabled"
    assert logger.stats() == {"rows_written": 0, "rows_dropped": 0, "queue_size": 0}
    logger.close()


@pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL not set")
def test_all_queued_rows_reach_postgres():
    import psycopg

    url = os.environ["TEST_DATABASE_URL"]
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS predictions")

    logger = PredictionLogger(url)
    logger.open()
    log_rows(logger, 250)
    logger.close()

    with psycopg.connect(url) as conn:
        count, distinct = conn.execute("SELECT count(*), count(DISTINCT request_id) FROM predictions").fetchone()
    assert count == 250 and distinct == 250
    assert logger.stats() == {"rows_written": 250, "rows_dropped": 0, "queue_size": 0}
