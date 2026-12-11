-- Prediction log. Created automatically by the API on startup if it doesn't exist.
CREATE TABLE IF NOT EXISTS predictions (
    id                  BIGSERIAL PRIMARY KEY,
    created_at          TIMESTAMPTZ      NOT NULL DEFAULT now(),
    request_id          TEXT             NOT NULL,
    model_version       TEXT             NOT NULL,
    inputs              JSONB            NOT NULL,
    failure_probability DOUBLE PRECISION NOT NULL,
    predicted_failure   BOOLEAN          NOT NULL,
    threshold           DOUBLE PRECISION NOT NULL,
    latency_ms          DOUBLE PRECISION NOT NULL
);

-- Most monitoring queries filter or group by time.
CREATE INDEX IF NOT EXISTS predictions_created_at_idx ON predictions (created_at);
