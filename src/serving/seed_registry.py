"""Import the exported Production model into the Compose registry, without retraining."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException


def model_digest(directory):
    directory = Path(directory)
    if not (directory / "MLmodel").is_file():
        raise ValueError("Exported MLflow model missing. Restore it with: dvc pull models/production.dvc")
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def seed_registry(directory, name, alias="champion", client=None):
    if "'" in name:
        raise ValueError("Model name must not contain a quote")
    client = client or mlflow.MlflowClient()
    try:
        existing = client.get_model_version_by_alias(name, alias)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
    else:
        # Starting the stack again must not undo a later manual model promotion.
        return {"action": "existing_alias", "name": name, "version": str(existing.version),
                "alias": alias, "source": existing.source}

    digest = model_digest(directory)
    # Validate the exported payload before creating any registry version.
    mlflow.pyfunc.load_model(str(directory))
    try:
        client.get_registered_model(name)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(name, tags={"purpose": "compose-serving"})

    versions = client.search_model_versions(f"name='{name}'")
    matches = [version for version in versions if version.tags.get("source_sha256") == digest]
    if len(matches) > 1:
        raise ValueError("Multiple imported versions match this export; inspect the registry")
    if matches:
        version = matches[0]
        action = "reused_version"
    else:
        mlflow.set_experiment("compose-production-import")
        origin = mlflow.models.Model.load(str(Path(directory) / "MLmodel"))
        with mlflow.start_run(run_name="import-exported-production") as run:
            mlflow.set_tags({"purpose": "compose-serving", "source_sha256": digest,
                             "origin_run_id": origin.run_id or "unknown"})
            mlflow.log_artifacts(str(directory), artifact_path="model")
        version = client.create_model_version(
            name, source=f"runs:/{run.info.run_id}/model", run_id=run.info.run_id,
            tags={"source_sha256": digest, "purpose": "compose-serving",
                  "origin_run_id": origin.run_id or "unknown"},
        )
        action = "imported"
    client.transition_model_version_stage(name, version.version, "Production", archive_existing_versions=False)
    client.set_registered_model_alias(name, alias, version.version)
    return {"action": action, "name": name, "version": str(version.version),
            "alias": alias, "source": version.source, "source_sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    result = seed_registry(args.model_dir, os.getenv("NIDS_MODEL_NAME", "adaptive-nids-xgb"),
                           os.getenv("NIDS_MODEL_ALIAS", "champion"))
    print("REGISTRY SEED PASS " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
