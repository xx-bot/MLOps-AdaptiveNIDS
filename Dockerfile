FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    OMP_NUM_THREADS=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-serving.txt ./
RUN python -m pip install -r requirements-serving.txt

COPY src/serving /app/serving
COPY examples/inference-request.json /app/examples/inference-request.json

EXPOSE 5000 8000
CMD ["mlflow", "models", "serve", "--model-uri", "models:/adaptive-nids-xgb@champion", "--env-manager", "local", "--host", "0.0.0.0", "--port", "8000"]
