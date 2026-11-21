from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, RESOURCE_DOES_NOT_EXIST

from serving import seed_registry as seed


@pytest.fixture
def bootstrap(tmp_path, monkeypatch):
    directory = tmp_path / "model"
    directory.mkdir()
    (directory / "MLmodel").write_text("run_id: original-production-run\n")
    (directory / "weights.json").write_text('{"weights": [1, 2]}')
    missing = MlflowException("Alias not found", error_code=RESOURCE_DOES_NOT_EXIST)
    client = Mock()
    client.get_model_version_by_alias.side_effect = missing
    client.search_model_versions.return_value = []
    client.create_model_version.return_value = SimpleNamespace(version="1", source="runs:/new/model")
    operations = {}
    for name in ("set_experiment", "start_run", "set_tags", "log_artifacts"):
        operation = MagicMock()
        monkeypatch.setattr(seed.mlflow, name, operation)
        operations[name] = operation
    operations["start_run"].return_value.__enter__.return_value.info.run_id = "new"
    loader = Mock()
    monkeypatch.setattr(seed.mlflow.pyfunc, "load_model", loader)
    monkeypatch.setattr(seed.mlflow.models.Model, "load", Mock(
        return_value=SimpleNamespace(run_id="original-production-run")))
    return directory, client, operations, loader


def test_existing_alias_preserves_later_manual_promotion(bootstrap):
    directory, client, operations, loader = bootstrap
    client.get_model_version_by_alias.side_effect = None
    client.get_model_version_by_alias.return_value = SimpleNamespace(version="7", source="runs:/later/model")

    result = seed.seed_registry(directory, "nids", client=client)

    assert result["version"] == "7" and result["action"] == "existing_alias"
    operations["log_artifacts"].assert_not_called()
    client.set_registered_model_alias.assert_not_called()
    client.transition_model_version_stage.assert_not_called()
    loader.assert_not_called()


def test_import_uploads_artifacts_before_registering_and_preserves_lineage(bootstrap):
    directory, client, operations, loader = bootstrap

    result = seed.seed_registry(directory, "nids", client=client)

    assert result["action"] == "imported"
    loader.assert_called_once_with(str(directory))
    operations["log_artifacts"].assert_called_once_with(str(directory), artifact_path="model")
    creation = client.create_model_version.call_args
    assert creation.kwargs["source"] == "runs:/new/model"
    assert creation.kwargs["tags"]["origin_run_id"] == "original-production-run"
    assert creation.kwargs["tags"]["source_sha256"] == seed.model_digest(directory)
    client.set_registered_model_alias.assert_called_once_with("nids", "champion", "1")


def test_retry_reuses_uploaded_version_instead_of_creating_duplicate(bootstrap):
    directory, client, operations, _ = bootstrap
    client.search_model_versions.return_value = [SimpleNamespace(
        version="2", source="runs:/previous/model", tags={"source_sha256": seed.model_digest(directory)})]

    result = seed.seed_registry(directory, "nids", client=client)

    assert result["action"] == "reused_version" and result["version"] == "2"
    operations["start_run"].assert_not_called()
    client.create_model_version.assert_not_called()
    client.set_registered_model_alias.assert_called_once_with("nids", "champion", "2")


def test_failed_upload_never_registers_or_changes_alias(bootstrap):
    directory, client, operations, _ = bootstrap
    operations["log_artifacts"].side_effect = RuntimeError("Artifact upload failed")

    with pytest.raises(RuntimeError, match="upload failed"):
        seed.seed_registry(directory, "nids", client=client)

    client.create_model_version.assert_not_called()
    client.set_registered_model_alias.assert_not_called()
    client.transition_model_version_stage.assert_not_called()


def test_invalid_export_never_creates_registry_version(bootstrap):
    directory, client, _, _ = bootstrap
    (directory / "MLmodel").unlink()
    with pytest.raises(ValueError, match="dvc pull"):
        seed.seed_registry(directory, "nids", client=client)
    client.create_model_version.assert_not_called()
    client.set_registered_model_alias.assert_not_called()


def test_tracking_error_is_not_treated_as_an_empty_registry(bootstrap):
    directory, client, operations, _ = bootstrap
    client.get_model_version_by_alias.side_effect = MlflowException("Service unavailable", error_code=INTERNAL_ERROR)
    with pytest.raises(MlflowException, match="Service unavailable"):
        seed.seed_registry(directory, "nids", client=client)
    operations["log_artifacts"].assert_not_called()
    client.create_model_version.assert_not_called()
