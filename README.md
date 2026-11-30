# Adaptive Network Intrusion Detection System

An MLOps project for detecting network attacks with XGBoost and simulating continual
retraining on UNSW-NB15 traffic. Zeek supplies live connection logs, DVC versions
datasets and exported models, and MLflow records experiments and model versions.

## What is implemented

- Offline UNSW-NB15 preprocessing and chronological stream batches.
- Live Zeek capture, ingestion, and mapping into the training feature schema.
- Reproducible training and validation with Recall, F1, and PR-AUC gates.
- GitHub Actions unit tests and a training pipeline that registers passing
  candidates in Staging with the `challenger` alias.
- Manual Production promotion, model export, and inference verification.
- Live prediction, verified-label ingestion, configurable scheduled/drift readiness,
  and automatic challenger comparison and application model reload via `run.py`.

The live runner requires independently verified labels; predictions do not supply
ground truth. Drift is monitored by default and needs calibration before enabling
it as a training trigger. See the [live runtime guide](docs/live-runtime.md).

## Quick start

Use Python 3.11 and run commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -q --junitxml=reports/pytest.xml
```

Unit tests use small fixtures and mocks; they run without the full datasets, Docker,
Zeek, or a running MLflow service. See [testing details](tests/README.md).

For training and registry operations, install `requirements-automation.txt` instead.
`requirements.txt` contains the full pinned environment for exploration and
notebooks; the smaller profiles use its versions as constraints.

## Model serving and horizontal scaling (LK 11)

Use Python 3.11 with `requirements-serving.txt`, Docker Engine and Compose v2.
SeaweedFS credentials belong in local `.env`; the exported Production model must
be available in `models/production/`. Set `GRAFANA_ADMIN_PASSWORD` in `.env` too.
On a new checkout, start storage with
`docker compose up -d s3` and restore it with `dvc pull models/production.dvc`.

### Prepare the registry and serve locally

```bash
docker compose up -d s3 mlflow-server model-init
source .venv/bin/activate
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
mlflow models serve --model-uri models:/adaptive-nids-xgb/Production \
  --env-manager local --host 127.0.0.1 --port 5002 --workers 1
```

Run the request in another terminal:

```bash
curl --fail-with-body http://127.0.0.1:5002/invocations \
  -H 'Content-Type: application/json' \
  --data-binary @examples/inference-single.json
```

The supplied example returns `{"predictions": [0]}`: 0 means Normal and 1 means
Attack. This verifies serving, not model accuracy. In Codespaces, forward ports
5001 and 5002 for browser/client access. The recorded execution was performed locally.

### Build the image using MLflow Models

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
mlflow models build-docker --model-uri models:/adaptive-nids-xgb/Production \
  --name adaptive-nids-model:lk11 --env-manager local
```

For an exact repeat of the recorded deployment, select `models:/adaptive-nids-xgb/1`.
The image contains the selected model at `/opt/ml/model` and serves on internal
port 8080. Build it before starting the full stack. A later model promotion requires
building a new image and recreating the replicas to deploy the new weights.

### Start three replicas behind one endpoint

```bash
docker compose up -d
docker compose ps
curl --fail-with-body http://127.0.0.1:8000/invocations \
  -H 'Content-Type: application/json' \
  --data-binary @examples/inference-single.json
```

| Service | Role | Local address |
|---|---|---|
| `gateway` | Nginx round-robin proxy to model replicas. | `http://127.0.0.1:8000` |
| `api-service` | Three instrumented instances of the image built by MLflow, one worker per instance. | Internal port 8080 |
| `mlflow-server` | Tracking UI, registry, SQLite metadata, and artifact proxy. | `http://127.0.0.1:5001` |
| `model-init` | One-time import of the exported Production model, then successful exit. | Internal only |
| `s3` | Existing SeaweedFS DVC storage. | `http://127.0.0.1:8333` |

The Compose registry is a separate deployment store seeded from the existing
Production export. Its SQLite metadata and artifacts persist in named volumes;
repeated initialization preserves existing aliases and versions.

`docker-compose.yaml` sets `deploy.replicas: 3`. Replicas do not publish the same
host port: only the gateway owns port 8000. The custom bridge `nids-network`
provides service discovery. Nginx refreshes its `api-service:8080` upstream pool
through Docker DNS as containers are added or removed. Response header
`X-NIDS-Upstream` identifies the actual backend that handled each request.
`depends_on` and healthchecks order registry initialization, API readiness, and proxy startup.

Named volumes `mlflow-db`, `mlflow-artifacts`, and `s3-data` retain metadata, models,
and DVC objects across container replacement. Model weights are baked into the
inference image, without a host-model mount or a database volume on the replicas.

### Change replica count dynamically

Increase to four without restarting the registry or gateway:

```bash
docker compose up -d --no-deps --scale api-service=4 --wait --wait-timeout 90 api-service
python3 scripts/verify_scaling.py --replicas 4 --output reports/lk11/scaling-4.json
```

Restore the three-replica demonstration:

```bash
docker compose up -d --no-deps --scale api-service=3 --wait --wait-timeout 90 api-service
python3 scripts/verify_scaling.py --replicas 3 --output reports/lk11/scaling-3.json
```

The scaling command waits for every replica to become healthy. The script sends
120 requests with concurrency 6, checks predictions directly on each replica,
and confirms measured gateway traffic reaches every replica. It records request
counts, response times, and the actual image ID. This is a functional workload
simulation, not a production capacity guarantee.

The `--scale` override controls that operation. A later plain `docker compose up -d`
reapplies the default count of three; change `deploy.replicas` to change the default.
`model-init` showing `Exited (0)` is expected. `docker compose down` retains named
volumes; `down -v` removes them. Ports use the `NIDS_*` settings in
`.env.example`. To change supporting-service code, rebuild its Dockerfile image;
the inference model image is built separately with the MLflow command above.

## Model observability (LK 12)

After building `adaptive-nids-model:lk11` as described above, fill in
`GRAFANA_ADMIN_PASSWORD` in local `.env`, then start the instrumented stack:

```bash
docker compose up -d --build
docker compose ps
```

Open [Grafana](http://127.0.0.1:3000/d/adaptive-nids-observability) for the
automatically provisioned dashboard, and [Prometheus targets](http://127.0.0.1:9090/targets)
to check that all three `nids-model` targets are UP. Grafana allows anonymous
Viewer access locally; editing requires the `admin` account and the password in
`.env`. Both monitoring ports bind to loopback. Persistent named volumes store
Grafana settings and Prometheus samples (retained for up to two days or 128 MB,
whichever limit is reached first).

`deploy/Dockerfile.monitoring` extends the genuine MLflow-built image with
Prometheus instrumentation. It uses MLflow's scoring server and baked model at
`/opt/ml/model`; `/ping`, `/invocations`, input validation and predictions retain
their MLflow behavior. Each replica exposes `/metrics` internally on port 8080.
[prometheus.yml](prometheus.yml) resolves `api-service` through Docker DNS every
five seconds and scrapes each replica separately every five seconds. Scraping
the gateway would mix independent counters and obscure replica health.

The dashboard shows HTTP p95 latency, requests/second, model **process** CPU cores
and resident RAM, predicted Attack probability and fraction, input flow duration,
healthy replicas, and HTTP errors. HTTP latency includes input parsing and score
instrumentation; `nids_inference_seconds` measures the original prediction call.
Score instrumentation performs an additional probability calculation. Its failures
are counted separately as `nids_score_observation_errors_total`.

Run a bounded three-minute workload with two feature-only MLflow request files:

```bash
python3 scripts/generate_monitoring_load.py --duration 180 \
  --shift-input /path/to/shifted-request.json
```

The reference input is `examples/inference-request.json`. The second input must
have the same feature schema and no labels; use an appropriate historical sample,
not the hidden final test set. The script submits traffic at 2, 6, and 3 requests
per second, switches profiles, and records statuses, replica distribution and
predictions in ignored `reports/lk12/workload.json`. Watch Grafana during the run.
Dynamic scaling still uses `docker compose up -d --no-deps --scale api-service=4
--wait api-service`; DNS discovers the new replica. The dashboard's expected count
of three is the coursework default and should be adjusted for another target count.

[Alert rules](deploy/monitoring/alerts.yml) flag unreachable replicas, missing
targets, HTTP p95 above 500 ms, or HTTP error ratio above 5%. These are initial
operational limits, separate from the 0.95 Recall/F1/PR-AUC registry gate.
Rules are evaluated by Prometheus; external alert delivery is not configured.

Changing probabilities, predicted classes, or feature distributions is a signal
to investigate possible drift, not a measured loss of accuracy. Confirm model
decay using reviewed, delayed ground-truth labels and re-evaluate Recall, F1 and
PR-AUC on a representative labeled window. Diagnose latency/resources separately;
increasing traffic can raise CPU without reducing model quality. This dashboard
does not automatically trigger retraining.

## Pipeline

```mermaid
flowchart LR
    A[Versioned dataset] --> B[Validate data and split]
    B --> C[Train XGBoost candidate]
    C --> D[Evaluate Recall, F1, PR-AUC]
    D --> E{All metrics >= 0.95?}
    E -->|Yes| F[MLflow Staging / challenger]
    E -->|No| G[Fail pipeline and retain current model]
    F --> H[Manual Production promotion]
```

The automatic gate reserves 20% of flow groups from `dataset.csv` for validation,
using seed 42. Duplicate flows stay together in one partition. Batch 7 remains
reserved for final testing and is excluded from the automatic gate.

Pushes and pull requests targeting `main` run tests on GitHub-hosted runners.
Successful pushes to `main`, or manual runs on `main`, continue on a self-hosted
runner with access to the DVC remote and persistent MLflow storage.

## Repository layout

| Path | Purpose |
|---|---|
| `src/production/` | Capture, ingestion, preprocessing, training, evaluation, and registry CLIs. |
| `src/simulation/` | Offline cleaning and historical stream simulation. |
| `src/config.py`, `src/dataset_io.py` | Shared configuration and dataset storage helpers. |
| `tests/` | Pytest suite and detailed testing notes. |
| `notebook/` | Exploratory analysis and preprocessing experiments. |
| `data/` | Raw and processed datasets; large files are managed by DVC. |
| `models/` | Exported Production model pointer and metadata. |
| `metrics/` | Training metrics tracked by Git. |
| `zeek_logs/example/` | Sample capture logs for ingestion examples. |
| `docs/` | Operations guide. |
| `.github/workflows/` | Automated testing and training workflow. |

Training settings live in [params.yaml](params.yaml), pipeline stages in
[dvc.yaml](dvc.yaml), and local S3 storage in
[docker-compose.yaml](docker-compose.yaml). Local datasets, captures, reports,
credentials, and MLflow storage are excluded from Git.

## Documentation

- [Live runtime guide](docs/live-runtime.md): one-command capture/inference,
  verified labels, short live demo mode, trigger policies, and recovery.
- [Operations guide](docs/operations.md): setup, DVC, simulation, live capture,
  configuration, Actions runner setup, and model registry commands.
- [Testing guide](tests/README.md): test coverage and local execution.

The recorded Production model is `adaptive-nids-xgb` v1 (`champion`), trained on
dataset `v1.1.0`. Its exported identity and lineage are recorded in
[models/production_model.yaml](models/production_model.yaml); see the
[registry reference](docs/operations.md#model-registry-and-inference) for usage
and historical evaluation results.

## Project information

Author: Alexander Angelo ([@xx-bot](https://github.com/xx-bot)).
Course: MLOps, Semester 5. Supervisor: Rizal Setya Perdana, S.Kom., M.Kom., Ph.D.
Licensed under the [MIT License](LICENSE).
