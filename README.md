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

## Run the system with Docker Compose

Prerequisites: Docker Engine with the Compose plugin, a local `.env` containing
the SeaweedFS credentials, and the exported model in `models/production/`.
For a new checkout, copy `.env.example` to `.env`, set `S3_SECRET_KEY`, start
storage with `docker compose up -d s3`, and restore the model with
`dvc pull models/production.dvc` using the matching local DVC credentials.
The DVC remote must already contain the exported model.

Start the complete system with one command (missing images are built automatically):

```bash
docker compose up -d
```

| Service | Role | Local address |
|---|---|---|
| `api-service` | MLflow REST inference; downloads the registered model through HTTP. | `http://127.0.0.1:8000` |
| `mlflow-server` | Tracking UI, registry, SQLite metadata, and proxied model artifacts. | `http://127.0.0.1:5001` |
| `model-init` | Imports the exported Production model on first startup; then exits successfully. | Internal only |
| `s3` | Existing SeaweedFS DVC storage. | `http://127.0.0.1:8333` |

The custom `nids-network` uses the bridge driver. Containers reach MLflow at
`http://mlflow-server:5000`; host port 5001 is for browser access. Named volumes
`mlflow-db`, `mlflow-artifacts`, and `s3-data` retain their data across container
replacement. `depends_on` waits for a healthy tracking server and successful
model import before starting inference.

The Compose registry is a separate deployment store, seeded from the existing
export without retraining. It does not mount the host `mlflow.db`, whose artifact
paths refer to the host filesystem. Existing aliases in the Compose registry are
preserved on subsequent startup. The API has no host-model bind mount: model
metadata and artifacts come from MLflow over the container network.

Verify container status, communication, and predictions:

```bash
docker compose ps
docker compose exec -T api-service python -m serving.verify
curl --fail-with-body http://127.0.0.1:8000/invocations \
  -H 'Content-Type: application/json' \
  --data-binary @examples/inference-request.json
```

The verification prints `DNS PASS`, `TRACKING HTTP PASS`, `MODEL DOWNLOAD PASS`,
and `INFERENCE PASS`. It compares REST predictions against the same registered
model. Save screenshots of `docker compose ps` and this verification command for
the technical report. `docker compose ps -a` also shows `model-init` with
`Exited (0)`, which is expected for the completed import.

Stop the stack with `docker compose down`; named volumes are retained. Avoid
`docker compose down -v` when retaining metadata, models, and DVC data. After
changing serving code or dependencies, use `docker compose up -d --build`.
Host ports and the initial model directory can be changed via the `NIDS_*`
settings documented in `.env.example`.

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
