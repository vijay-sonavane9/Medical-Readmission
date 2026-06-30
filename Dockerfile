# syntax=docker/dockerfile:1
#
# Containerizes the FastAPI risk-scoring service.
# Build AFTER training (the image bundles artifacts/model.joblib):
#
#   python src/train.py --data data/diabetic_data.csv
#   docker build -t readmission-api .
#   docker run -p 8000:8000 readmission-api      # -> http://localhost:8000/docs
#
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# libgomp1 is required by LightGBM at runtime; curl for the healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only what the API needs at runtime.
COPY src/ ./src/
COPY api/ ./api/
COPY artifacts/ ./artifacts/

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fs http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
