"""Run inside api-service to verify DNS, metadata/artifact access, and real inference."""

import json
import os
import socket
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import mlflow
import pandas as pd


def verify():
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
    name = os.environ.get("NIDS_MODEL_NAME", "adaptive-nids-xgb")
    alias = os.environ.get("NIDS_MODEL_ALIAS", "champion")
    host = urlparse(tracking_uri).hostname
    address = socket.gethostbyname(host)
    print(f"DNS PASS: {host} -> {address}", flush=True)
    with urlopen(tracking_uri + "/health", timeout=10) as response:
        assert response.status == 200
    print(f"TRACKING HTTP PASS: {tracking_uri}/health", flush=True)

    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(name, alias)
    model_uri = f"models:/{name}/{version.version}"
    model = mlflow.pyfunc.load_model(model_uri)
    print(f"MODEL DOWNLOAD PASS: {model_uri} (@{alias}), source={version.source}", flush=True)

    payload = json.loads(Path("/app/examples/inference-request.json").read_text())
    frame = pd.DataFrame(**payload["dataframe_split"])
    expected = model.predict(frame).tolist()
    request = Request("http://api-service:8000/invocations", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        actual = json.load(response)
    if actual.get("predictions") != expected:
        raise RuntimeError("API predictions differ from the registered model")
    report = {"passed": True, "tracking_uri": tracking_uri, "resolved_ip": address,
              "model_uri": model_uri, "alias": alias, "run_id": version.run_id,
              "source": version.source, "predictions": actual["predictions"],
              "rows": len(frame)}
    print("INFERENCE PASS " + json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    verify()
