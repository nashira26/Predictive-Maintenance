# Small image for the prediction API. Training is done outside the container;
# the trained model in models/ is copied in.
FROM python:3.12-slim

# LightGBM and XGBoost need the OpenMP runtime.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/models \
    PORT=8080

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pm/ pm/
COPY app/ app/
COPY sql/ sql/
COPY models/ models/

# Run as a non-root user.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8080
# Cloud Run sets PORT; default 8080 for local runs.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
