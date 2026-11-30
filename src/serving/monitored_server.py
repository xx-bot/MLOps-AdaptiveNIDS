"""MLflow's scoring server with inference and process metrics on the same replica."""
import logging
import time

import mlflow.pyfunc
from mlflow.pyfunc import scoring_server
from fastapi.responses import Response
from prometheus_client import Counter, Histogram, CONTENT_TYPE_LATEST, generate_latest

REQUESTS = Counter("nids_requests_total", "Completed inference HTTP requests", ["status"])
LATENCY = Histogram("nids_request_seconds", "HTTP inference latency, including parsing and score monitoring",
                    buckets=(.001,.005,.01,.025,.05,.1,.25,.5,1,2,5))
INFERENCE = Histogram("nids_inference_seconds", "Model prediction latency before score monitoring",
                      buckets=(.001,.005,.01,.025,.05,.1,.25,.5,1,2,5))
PREDICTIONS = Counter("nids_predictions_total", "Predicted records, not verified ground truth", ["label"])
SCORES = Histogram("nids_attack_probability", "Predicted Attack probabilities; not accuracy",
                   buckets=(.01,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99,1))
FEATURE = Histogram("nids_flow_duration_seconds", "Input flow duration, a distribution proxy",
                    buckets=(.0001,.001,.01,.1,1,10,60,600))
SCORE_ERRORS = Counter("nids_score_observation_errors_total", "Failures in score instrumentation")
for label in ("0", "1"):
    PREDICTIONS.labels(label).inc(0)
for status in ("200", "400", "500"):
    REQUESTS.labels(status).inc(0)


class ObservedModel:
    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def predict(self, data, params=None):
        start = time.perf_counter()
        try:
            predictions = self.model.predict(data, params=params)
        finally:
            INFERENCE.observe(time.perf_counter() - start)
        for label in predictions:
            PREDICTIONS.labels(str(int(label))).inc()
        try:
            python_model = self.model.unwrap_python_model()
            scores = python_model.model.predict_proba(python_model._encode(data))[:, 1]
            for score in scores:
                SCORES.observe(float(score))
            for value in data["dur"]:
                FEATURE.observe(float(value))
        except Exception as error:
            SCORE_ERRORS.inc()
            logging.warning("Score instrumentation failed: %s", type(error).__name__)
        return predictions


app = scoring_server.init(ObservedModel(mlflow.pyfunc.load_model("/opt/ml/model")))


@app.middleware("http")
async def observe_request(request, call_next):
    if request.url.path != "/invocations":
        return await call_next(request)
    start = time.perf_counter()
    status = "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        REQUESTS.labels(status).inc()
        LATENCY.observe(time.perf_counter() - start)


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})
