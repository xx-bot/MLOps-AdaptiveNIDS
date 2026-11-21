import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import live_runtime as live


class FakeModel:
    def predict(self, features):
        return (features["sport"].to_numpy() % 2).astype(int)

    def unwrap_python_model(self):
        return self

    def predict_proba(self, features):
        return np.where(self.predict(features), 0.99, 0.01)


def record(index):
    return {"uid": f"flow-{index}", "ts": float(index), "id.orig_h": "192.0.2.1",
            "id.resp_h": "192.0.2.2", "id.orig_p": 40000 + index, "id.resp_p": 443,
            "proto": "tcp", "conn_state": "SF", "duration": 1,
            "orig_bytes": 100, "resp_bytes": 200, "orig_pkts": 2, "resp_pkts": 3}


@pytest.fixture
def setup(tmp_path):
    cfg = live.settings(demo=True)
    cfg["runtime"].update(min_new_labeled=30, min_train_per_class=5, min_eval_per_class=2)
    state = live.State(tmp_path / "state.db", now=0)
    active = SimpleNamespace(model=FakeModel(), version="1", refresh=Mock(return_value=False))
    path = tmp_path / "live_1" / "conn.log"
    path.parent.mkdir()
    yield cfg, state, active, path
    state.close()


def feed(setup, count=120, start=0, now=10):
    cfg, state, active, path = setup
    with path.open("a") as stream:
        for index in range(start, start + count):
            stream.write(json.dumps(record(index)) + "\n")
    return live.ingest_log(state, path, active, cfg, now=now)


def label(setup, count=120, start=0):
    cfg, state, active, path = setup
    labels = path.parent / "labels.csv"
    labels.write_text("capture_id,uid,Label\n" + "".join(
        f"live_1,flow-{index},{index % 2}\n" for index in range(start, start + count)))
    return state.label_file(labels)


def test_live_predictions_are_never_verified_labels(setup, caplog):
    cfg, state, active, path = setup
    assert feed(setup) == 120
    assert state.db.execute("SELECT COUNT(label) FROM flows").fetchone()[0] == 0
    snapshot, reason = live.trigger(state, cfg, now=100)
    assert snapshot is None and "verified" in reason
    assert "SUSPECTED_ATTACK" in caplog.text


def test_partial_lines_wait_and_restart_does_not_repeat_predictions(setup):
    cfg, state, active, path = setup
    payload = json.dumps(record(1))
    path.write_text(payload[:20])
    assert live.ingest_log(state, path, active, cfg) == 0
    with path.open("a") as handle:
        handle.write(payload[20:] + "\n")
    assert live.ingest_log(state, path, active, cfg) == 1
    state.db.commit()
    other = live.State(path.parent.parent / "state.db")
    try:
        assert live.ingest_log(other, path, active, cfg) == 0
        assert other.db.execute("SELECT COUNT(*) FROM flows").fetchone()[0] == 1
    finally:
        other.close()


def test_prediction_failure_does_not_advance_cursor(setup):
    cfg, state, active, path = setup
    active.model.predict = Mock(side_effect=ValueError("schema mismatch"))
    path.write_text(json.dumps(record(1)) + "\n")
    with pytest.raises(ValueError, match="schema mismatch"):
        live.ingest_log(state, path, active, cfg)
    assert state.db.execute("SELECT COUNT(*) FROM flows").fetchone()[0] == 0
    assert state.db.execute("SELECT COUNT(*) FROM cursors").fetchone()[0] == 0


def test_trigger_occurs_during_incremental_inference_only_after_time_and_labels(setup):
    cfg, state, active, path = setup
    feed(setup, count=50)
    label(setup, count=50)
    assert live.trigger(state, cfg, now=30)[0] is None
    snapshot, _ = live.trigger(state, cfg, now=61)
    assert snapshot is not None
    assert set(snapshot["training"].Label) == set(snapshot["evaluation"].Label) == {0, 1}
    assert set(snapshot["training"].Stime).isdisjoint(snapshot["evaluation"].Stime)
    with state.db:
        state.db.execute("INSERT INTO jobs VALUES (?,?,?,?)", (snapshot["id"], 61, "failed", "{}"))
    assert live.trigger(state, cfg, now=62)[1] == "training cooldown"
    assert "already attempted" in live.trigger(state, cfg, now=150)[1]
    feed(setup, count=50, start=50)
    label(setup, count=100)
    assert live.trigger(state, cfg, now=150)[0]["id"] != snapshot["id"]


def test_completed_job_consumes_new_flows_but_retains_training_history(setup):
    cfg, state, active, path = setup
    feed(setup)
    label(setup)
    snapshot, _ = live.trigger(state, cfg, now=100)
    state.db.execute("INSERT INTO jobs VALUES (?,?,?,?)", (snapshot["id"], 100, "running", "{}"))
    state.finish(snapshot["id"], "retained", {}, snapshot["flow_ids"], now=100)
    assert live.trigger(state, cfg, now=200)[0] is None
    assert state.get("last_completed") == 100
    assert len(state.labeled(200, cfg["runtime"])) == 120


def test_label_import_is_atomic_and_rejects_conflicts(setup):
    cfg, state, active, path = setup
    feed(setup)
    labels = path.parent / "labels.csv"
    labels.write_text("capture_id,uid,Label\nlive_1,flow-1,0\nlive_1,flow-1,1\n")
    with pytest.raises(ValueError, match="Conflicting"):
        state.label_file(labels)
    assert state.db.execute("SELECT COUNT(label) FROM flows").fetchone()[0] == 0


def test_one_class_or_insufficient_holdout_blocks_training(setup):
    cfg, state, active, path = setup
    feed(setup)
    state.db.execute("UPDATE flows SET label=0")
    state.db.commit()
    assert "Normal/Attack" in live.trigger(state, cfg, now=100)[1]


def test_restart_marks_running_job_interrupted(setup):
    cfg, state, active, path = setup
    state.db.execute("INSERT INTO jobs VALUES ('id',0,'running','{}')")
    state.db.commit()
    other = live.State(path.parent.parent / "state.db", now=0)
    try:
        assert other.db.execute("SELECT status FROM jobs").fetchone()[0] == "interrupted"
        assert other.get("last_completed") == 0
    finally:
        other.close()


def test_process_lock_blocks_second_runner(tmp_path):
    with live.runtime_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another runner"):
            with live.runtime_lock(tmp_path):
                pass


def test_recovery_never_signals_a_reused_pid(setup, monkeypatch):
    cfg, state, active, path = setup
    state.put("capture_process", {"pid": 123, "started": "old"})
    monkeypatch.setattr(live, "process_identity", lambda pid: {"pid": pid, "started": "new"})
    kill = Mock()
    monkeypatch.setattr(live.os, "kill", kill)
    live.recover_capture(state)
    kill.assert_not_called()
    assert state.get("capture_process") is None


def test_failed_alias_reload_keeps_loaded_model():
    client = Mock()
    client.get_model_version_by_alias.return_value.version = "1"
    loader = Mock(return_value=FakeModel())
    active = live.ActiveModel("serving", client, loader)
    assert active.refresh()
    old = active.model
    client.get_model_version_by_alias.return_value.version = "2"
    loader.side_effect = ValueError("missing artifact")
    with pytest.raises(ValueError):
        active.refresh(pd.DataFrame({"sport": [1]}))
    assert active.model is old and active.version == "1"


def test_successful_alias_reload_switches_application_model():
    client = Mock()
    client.get_model_version_by_alias.return_value.version = "1"
    active = live.ActiveModel("serving", client, Mock(side_effect=[FakeModel(), FakeModel()]))
    active.refresh()
    old = active.model
    client.get_model_version_by_alias.return_value.version = "2"
    assert active.refresh(pd.DataFrame({"sport": [1]}))
    assert active.model is not old and active.version == "2"


def test_failed_promotion_restores_old_stage_and_alias():
    client = Mock()
    client.get_model_version_by_alias.return_value.version = "1"
    client.set_registered_model_alias.side_effect = [RuntimeError("unavailable"), None, None]
    with pytest.raises(RuntimeError, match="unavailable"):
        live.promote(client, "serving", "2", "1")
    client.transition_model_version_stage.assert_any_call("serving", "1", "Production", archive_existing_versions=False)
    client.set_registered_model_alias.assert_any_call("serving", "champion", "1")


def test_changed_champion_aborts_promotion_without_writes():
    client = Mock()
    client.get_model_version_by_alias.return_value.version = "3"
    with pytest.raises(ValueError, match="changed during training"):
        live.promote(client, "serving", "2", "1")
    client.transition_model_version_stage.assert_not_called()


def test_psi_handles_constant_baseline_and_unseen_categories():
    assert live.psi(pd.Series([1] * 200), pd.Series([1] * 200)) == pytest.approx(0)
    assert live.psi(pd.Series([1] * 200), pd.Series([2] * 200)) > 0.2
    assert live.psi(pd.Series(["tcp"] * 200), pd.Series(["udp"] * 200)) > 0.2


def test_capture_permission_error_shows_diagnostic_and_exact_setup_command(tmp_path):
    logfile = tmp_path / "process.log"
    logfile.write_text("pcap_error: Attempt to create packet socket failed - CAP_NET_RAW may be required")
    error = live.capture_error(1, logfile, "/opt/zeek/bin/zeek")
    assert isinstance(error, live.CaptureError)
    assert "CAP_NET_RAW" in str(error)
    assert "sudo setcap cap_net_raw,cap_net_admin=ep /opt/zeek/bin/zeek" in str(error)
    assert "regular user" in str(error)


def test_other_capture_error_preserves_cause_without_permission_advice(tmp_path):
    logfile = tmp_path / "process.log"
    logfile.write_text("fatal error: unknown Zeek identifier")
    error = live.capture_error(1, logfile, "/opt/zeek/bin/zeek")
    assert "unknown Zeek identifier" in str(error)
    assert "setcap" not in str(error)


def test_incremental_preprocessing_preserves_window_context(setup):
    cfg, state, active, path = setup
    feed(setup, count=60)
    feed(setup, count=60, start=60)
    saved = pd.DataFrame([json.loads(row[0]) for row in state.db.execute("SELECT features FROM flows ORDER BY rowid")])
    expected = live.map_zeek_to_unsw_schema(pd.DataFrame([live.normalized_record(record(i)) for i in range(120)]))
    pd.testing.assert_frame_equal(saved, expected.drop(columns="Label"), check_dtype=False)


def test_flow_deduplication_normalizes_numeric_types():
    first, second = record(1), record(1)
    first["ts"], first["id.orig_p"] = 1, "40001"
    assert live.flow_identity(live.normalized_record(first)) == live.flow_identity(live.normalized_record(second))


def test_drift_uses_distinct_windows_and_does_not_trigger_when_monitor_only(setup):
    cfg, state, active, path = setup
    cfg["runtime"]["drift"].update(window_rows=100, consecutive_windows=2)
    feed(setup, count=100)
    assert live.update_drift(state, cfg["runtime"])["baseline"]
    feed(setup, count=100, start=100)
    live.update_drift(state, cfg["runtime"])
    before = state.get("drift")["streak"]
    live.update_drift(state, cfg["runtime"])
    assert state.get("drift")["streak"] == before
    state.put("drift", {"sustained": True, "streak": 3})
    label(setup, count=200)
    assert live.trigger(state, cfg, now=20)[0] is None
    cfg["runtime"]["drift"]["trigger_enabled"] = True
    assert live.trigger(state, cfg, now=20)[0] is not None


@pytest.mark.parametrize("item", ["runtime.poll_seconds=0", "runtime.min_new_labeled=1.5",
                                   "runtime.typo=1", "runtime.auto_promote=maybe"])
def test_invalid_settings_fail_early(item):
    with pytest.raises(ValueError):
        live.settings([item])


def test_demo_never_promotes_and_does_not_change_actions_gates():
    before = live.settings()
    demo = live.settings(demo=True)
    assert not demo["runtime"]["auto_promote"]
    assert demo["runtime"]["candidate_model_name"].endswith("-demo")
    assert demo["train"] == before["train"]


def test_recall_first_policy_accepts_f1_tradeoff_at_exact_boundary():
    from set_champion import verdict
    gate = live.settings()["train"]["promote"]
    assert verdict({"champion": {"recall": .97, "f1": .98},
                    "challenger": {"recall": .972, "f1": .97}}, gate)
    assert not verdict({"champion": {"recall": .97, "f1": .98},
                        "challenger": {"recall": .969, "f1": .99}}, gate)


def test_retrain_failure_preserves_active_model_and_records_job(setup, monkeypatch, tmp_path):
    cfg, state, active, path = setup
    feed(setup)
    label(setup)
    snapshot, _ = live.trigger(state, cfg, now=100)
    original = active.model
    monkeypatch.setattr(live, "BASE_PATH", tmp_path)
    monkeypatch.setattr(live, "dvc_snapshot", Mock(side_effect=RuntimeError("storage offline")))
    result = live.retrain(state, snapshot, cfg, active, now=100)
    assert "storage offline" in result["reason"]
    assert active.model is original and active.version == "1"
    assert state.db.execute("SELECT status FROM jobs").fetchone()[0] == "failed"
    assert state.get("last_completed") == 0


def test_failed_dvc_export_never_changes_champion(setup, monkeypatch, tmp_path):
    import evaluate_model
    import register_validated_model
    import train

    cfg, state, active, path = setup
    cfg["runtime"]["auto_promote"] = True
    cfg["runtime"]["candidate_model_name"] = "serving"
    active.name, active.client = "serving", Mock()
    active.loader = Mock(return_value=FakeModel())
    feed(setup)
    label(setup)
    snapshot, _ = live.trigger(state, cfg, now=100)
    monkeypatch.setattr(live, "BASE_PATH", tmp_path)
    monkeypatch.setattr(live, "check_datasets", Mock(return_value={"passed": True}))
    monkeypatch.setattr(live, "dvc_snapshot", Mock(side_effect=[None, RuntimeError("export failed")]))
    monkeypatch.setattr(train, "train_model", Mock(return_value={}))
    monkeypatch.setattr(evaluate_model, "evaluate", Mock(return_value={"passed": True, "metrics": {"recall": 1., "f1": 1.}}))
    monkeypatch.setattr(register_validated_model, "register_validated_model", Mock(return_value={"version": "2"}))
    monkeypatch.setattr(live.mlflow.artifacts, "download_artifacts", Mock(return_value=str(tmp_path / "export")))
    # Force a positive comparison while preserving the real pipeline's failure ordering.
    import set_champion
    monkeypatch.setattr(set_champion, "score", Mock(return_value={"recall": .98, "f1": .99}))
    result = live.retrain(state, snapshot, cfg, active, now=100)
    assert "export failed" in result["reason"]
    active.client.transition_model_version_stage.assert_not_called()
    assert active.version == "1"


def test_entry_point_stops_capture_for_trigger_then_resumes(tmp_path, monkeypatch):
    import importlib.util
    import time

    spec = importlib.util.spec_from_file_location("live_entry_point", live.BASE_PATH / "run.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    cfg = live.settings(demo=True)
    cfg["runtime"].update(interval_seconds=0.01, poll_seconds=0.01)
    labels = tmp_path / "labels.csv"
    labels.write_text("capture_id,uid,Label\n" + "".join(
        f"demo_1,flow-{i},{i % 2}\n" for i in range(120)))
    producer = tmp_path / "fake-zeek"
    producer.write_text(
        f"#!{__import__('sys').executable}\n"
        "import json,time\nfrom pathlib import Path\n"
        f"rows=json.loads({json.dumps([record(i) for i in range(120)])!r})\n"
        "try:\n"
        " with open('conn.log','w',buffering=1) as stream:\n"
        "  for row in rows:\n"
        "   stream.write(json.dumps(row)+'\\n'); time.sleep(.002)\n"
        "  while True: time.sleep(1)\n"
        "except KeyboardInterrupt: pass\n"
        "finally: Path('stopped').touch()\n")
    producer.chmod(0o755)
    monkeypatch.setattr(entry, "BASE_PATH", tmp_path)
    monkeypatch.setattr(entry, "settings", lambda *args: cfg)
    monkeypatch.setattr(entry, "find_zeek_binary", lambda: str(producer))
    monkeypatch.setattr(entry, "get_available_interfaces", lambda: ["lo"])
    active = SimpleNamespace(model=FakeModel(), version="1", refresh=Mock(return_value=False))
    monkeypatch.setattr(entry, "ActiveModel", lambda name: active)
    calls = []
    def training(state, snapshot, settings_cfg, current):
        assert (tmp_path / "zeek_logs/demo_1/stopped").exists()
        assert len(snapshot["flow_ids"]) >= 30
        calls.append(snapshot["id"])
    monkeypatch.setattr(entry, "retrain", training)
    interrupted = []
    def ingest(state, path, model, settings_cfg):
        if path.parent.name == "demo_2" and not interrupted:
            interrupted.append(True)
            # Let the producer install its signal handler before final cleanup.
            time.sleep(.05)
            raise KeyboardInterrupt
        return live.ingest_log(state, path, model, settings_cfg)
    monkeypatch.setattr(entry, "ingest_log", ingest)
    monkeypatch.setattr(__import__('sys'), "argv", ["run.py", "-i", "lo", "--demo", "--labels", str(labels)])
    entry.main()
    assert len(calls) == 1
    assert (tmp_path / "zeek_logs/demo_2/stopped").exists()


def test_entry_point_reports_capture_permissions_and_exits_cleanly(tmp_path, monkeypatch, caplog):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("failed_capture_entry", live.BASE_PATH / "run.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    cfg = live.settings(demo=True)
    cfg["runtime"]["poll_seconds"] = .01
    producer = tmp_path / "failed-zeek"
    producer.write_text(f"#!{sys.executable}\nimport sys\n"
                        "print('pcap_error: CAP_NET_RAW may be required', file=sys.stderr)\n"
                        "sys.exit(1)\n")
    producer.chmod(0o755)
    monkeypatch.setattr(entry, "BASE_PATH", tmp_path)
    monkeypatch.setattr(entry, "settings", lambda *args: cfg)
    monkeypatch.setattr(entry, "find_zeek_binary", lambda: str(producer))
    monkeypatch.setattr(entry, "get_available_interfaces", lambda: ["lo"])
    active = SimpleNamespace(model=FakeModel(), version="1", refresh=Mock(return_value=False))
    monkeypatch.setattr(entry, "ActiveModel", lambda name: active)
    train = Mock()
    monkeypatch.setattr(entry, "retrain", train)
    monkeypatch.setattr(sys, "argv", ["run.py", "-i", "lo", "--demo"])
    assert entry.main() == 1
    assert "CAP_NET_RAW" in caplog.text and "sudo setcap" in caplog.text
    train.assert_not_called()
    state = live.State(tmp_path / cfg["runtime"]["state_dir"] / "state.db")
    try:
        assert state.get("capture_process") is None
    finally:
        state.close()


def test_failed_inference_is_not_repeated_during_shutdown(tmp_path, monkeypatch):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("inference_failure_entry", live.BASE_PATH / "run.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    cfg = live.settings(demo=True)
    monkeypatch.setattr(entry, "BASE_PATH", tmp_path)
    monkeypatch.setattr(entry, "settings", lambda *args: cfg)
    monkeypatch.setattr(entry, "find_zeek_binary", lambda: "/test/zeek")
    monkeypatch.setattr(entry, "get_available_interfaces", lambda: ["lo"])
    active = SimpleNamespace(model=FakeModel(), version="1", refresh=Mock(return_value=False))
    monkeypatch.setattr(entry, "ActiveModel", lambda name: active)
    process = Mock(pid=123, returncode=None)
    process.poll.return_value = None
    process.send_signal.side_effect = lambda signal: setattr(process.poll, "return_value", 0)
    process.wait.return_value = 0
    monkeypatch.setattr(entry.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(entry, "process_identity", lambda pid: None)
    ingest = Mock(side_effect=ValueError("inference failed"))
    monkeypatch.setattr(entry, "ingest_log", ingest)
    monkeypatch.setattr(sys, "argv", ["run.py", "-i", "lo", "--demo"])
    with pytest.raises(ValueError, match="inference failed"):
        entry.main()
    ingest.assert_called_once()
    process.send_signal.assert_called_once()
    process.wait.assert_called_once()
    state = live.State(tmp_path / cfg["runtime"]["state_dir"] / "state.db")
    try:
        assert state.get("capture_process") is None
        assert state.db.execute("SELECT offset FROM cursors").fetchone()[0] == 0
    finally:
        state.close()
