FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

COPY pyproject.toml README.md ./
COPY clusterguard ./clusterguard

RUN pip install --no-cache-dir ".[gcp]"

EXPOSE 8080

# Serves ClusterGuard via the ADK API server for Cloud Run deployment.
CMD ["sh", "-c", "adk api_server --host 0.0.0.0 --port ${PORT} ."]
