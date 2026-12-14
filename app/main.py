"""FastAPI service: POST /predict, GET /health.

Run locally:  uvicorn app.main:app --reload
Settings (environment variables):
  MODEL_DIR     folder with model.joblib and metadata.json (default: models)
  DATABASE_URL  Postgres connection string for the prediction log (optional)
  LOG_LEVEL     default INFO
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.db import PredictionLogger
from app.logging_setup import configure
from app.model_service import ModelService
from app.schemas import HealthResponse, PredictRequest, PredictResponse

log = logging.getLogger("app")


def create_app(model_service: ModelService | None = None, prediction_logger: PredictionLogger | None = None) -> FastAPI:
    """Build the app. Tests pass in a fake model and logger; production loads them at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure(os.environ.get("LOG_LEVEL", "INFO"))
        app.state.model = model_service
        if app.state.model is None:
            model_dir = os.environ.get("MODEL_DIR", "models")
            try:
                app.state.model = ModelService.load(model_dir)
                log.info("model loaded", extra={"model_version": app.state.model.version})
            except Exception as exc:
                log.error("could not load model from %s: %s", model_dir, exc)
        app.state.db = prediction_logger or PredictionLogger(os.environ.get("DATABASE_URL"))
        app.state.db.open()  # starts the prediction log writer when DATABASE_URL is set
        yield
        app.state.db.close()  # writes any queued rows, then stops the writer

    app = FastAPI(
        title="Predictive maintenance API",
        description="Predicts machine failure from milling-machine readings (AI4I 2020 benchmark).",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["x-request-id"] = request_id
        log.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": latency_ms,
            },
        )
        return response

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        model = request.app.state.model
        body = HealthResponse(
            status="ok" if model else "unavailable",
            model_version=model.version if model else None,
            database=request.app.state.db.health(),
            **request.app.state.db.stats(),
        )
        if model is None:
            raise HTTPException(status_code=503, detail=body.model_dump())
        return body

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, request: Request):
        model: ModelService | None = request.app.state.model
        if model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        start = time.perf_counter()
        probability = model.predict_proba(req)
        predicted = probability >= model.threshold
        flagged = model.out_of_range(req)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        request_id = request.state.request_id
        # Only queues the row; a writer thread inserts in batches, so the database never
        # slows a prediction down or fails it.
        request.app.state.db.log_prediction(
            request_id,
            model.version,
            req.model_dump(),
            probability,
            predicted,
            model.threshold,
            latency_ms,
        )
        return PredictResponse(
            failure_probability=round(probability, 4),
            predicted_failure=predicted,
            threshold=model.threshold,
            model_version=model.version,
            out_of_training_range=flagged,
            request_id=request_id,
        )

    return app


app = create_app()
