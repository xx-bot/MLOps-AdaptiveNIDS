"""Live inference, verified-label storage, retraining, and model replacement.

Predictions never become ground truth. SQLite transactions bind each log cursor
to its predictions, and immutable DVC snapshots identify every training attempt.
"""

import copy
import csv
import fcntl
import json
import logging
import math
import os
import signal
import shlex
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml

from config import BASE_PATH, load_config, resolve_tracking_uri, set_by_path
from pipeline_utils import (attack_probabilities, check_datasets, file_md5, fingerprint, prepare_frame,
                            row_hashes, write_json)
from preprocess_data import map_zeek_to_unsw_schema

LOG = logging.getLogger(__name__)
DAY = 86400


def settings(overrides=(), demo=False):
    cfg = yaml.safe_load((BASE_PATH / "params.yaml").read_text())
    cfg["train"] = load_config()
    for item in overrides:
        key, separator, raw = item.partition("=")
        if not separator:
            raise ValueError("--set expects a root-level key=value, e.g. runtime.poll_seconds=2")
        node = cfg
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                raise ValueError(f"Unknown setting: {key}")
            node = node[part]
        set_by_path(cfg, key, yaml.safe_load(raw))
    runtime = cfg["runtime"]
    if demo:
        runtime.update(state_dir="runtime/demo", interval_seconds=60,
                       cooldown_seconds=60, min_new_labeled=30,
                       min_train_per_class=5, min_eval_per_class=2,
                       auto_promote=False)
        runtime["candidate_model_name"] = cfg["train"]["mlflow"]["serving_model_name"] + "-demo"
    else:
        runtime["candidate_model_name"] = cfg["train"]["mlflow"]["serving_model_name"]
    for key in ("poll_seconds", "interval_seconds", "cooldown_seconds", "min_new_labeled",
                "min_train_per_class", "min_eval_per_class", "lookback_days", "max_train_rows"):
        value = runtime[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"runtime.{key} must be positive and finite")
    for key in ("min_new_labeled", "min_train_per_class", "min_eval_per_class", "max_train_rows"):
        if type(runtime[key]) is not int:
            raise ValueError(f"runtime.{key} must be an integer")
    if runtime["max_train_rows"] < 2 * runtime["min_train_per_class"]:
        raise ValueError("max_train_rows cannot fit the minimum examples of each class")
    if not 0 <= runtime["replay_fraction"] < 1:
        raise ValueError("runtime.replay_fraction must be in [0, 1)")
    for key in ("alert_probability", "max_f1_drop", "min_recall_gain"):
        if not 0 <= runtime[key] <= 1:
            raise ValueError(f"Invalid runtime.{key}")
    drift = runtime["drift"]
    if type(drift["window_rows"]) is not int or drift["window_rows"] < 100 or not 0 < drift["feature_fraction"] <= 1 or drift["psi_threshold"] <= 0:
        raise ValueError("Invalid drift window, feature fraction, or PSI threshold")
    if drift["consecutive_windows"] < 1:
        raise ValueError("drift.consecutive_windows must be positive")
    for key in ("auto_promote",):
        if type(runtime[key]) is not bool:
            raise ValueError(f"runtime.{key} must be a boolean")
    if type(drift["trigger_enabled"]) is not bool:
        raise ValueError("runtime.drift.trigger_enabled must be a boolean")
    return cfg


@contextmanager
def runtime_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "runner.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another runner is using {directory}") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class State:
    def __init__(self, path, now=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS cursors (path TEXT PRIMARY KEY, offset INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS flows (
                flow_id TEXT PRIMARY KEY, capture_id TEXT NOT NULL, uid TEXT NOT NULL,
                observed REAL NOT NULL, raw TEXT NOT NULL, features TEXT NOT NULL,
                prediction INTEGER NOT NULL, probability REAL NOT NULL, version TEXT NOT NULL,
                label INTEGER CHECK(label IN (0,1)), holdout INTEGER NOT NULL,
                consumed INTEGER NOT NULL DEFAULT 0, UNIQUE(capture_id, uid));
            CREATE TABLE IF NOT EXISTS jobs (
                snapshot_id TEXT PRIMARY KEY, started REAL NOT NULL, status TEXT NOT NULL,
                receipt TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS flows_time ON flows(observed);
        """)
        if self.get("last_completed") is None:
            self.put("last_completed", time.time() if now is None else now)
        # A killed job is not blindly re-executed after a restart.
        with self.db:
            self.db.execute("UPDATE jobs SET status='interrupted' WHERE status='running'")

    def close(self):
        self.db.close()

    def get(self, key, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, key, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))

    def label_file(self, path):
        path = Path(path)
        if not path.exists():
            return 0
        labels = {}
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"capture_id", "uid", "Label"} <= set(reader.fieldnames or []):
                raise ValueError("Verified-label CSV requires capture_id,uid,Label")
            for row in reader:
                key = (row["capture_id"], row["uid"])
                if not all(key) or row["Label"] not in {"0", "1"}:
                    raise ValueError("Verified labels must have a capture ID, UID, and binary Label")
                value = int(row["Label"])
                if key in labels and labels[key] != value:
                    raise ValueError(f"Conflicting verified labels for {key}")
                labels[key] = value
        changed = 0
        with self.db:
            for (capture, uid), value in labels.items():
                changed += self.db.execute(
                    "UPDATE flows SET label=?, consumed=0 WHERE capture_id=? AND uid=? "
                    "AND (label IS NULL OR label != ?)", (value, capture, uid, value)).rowcount
        return changed

    def labeled(self, now, runtime):
        cutoff = now - runtime["lookback_days"] * DAY
        return [dict(row) for row in self.db.execute(
            "SELECT * FROM flows WHERE label IS NOT NULL AND observed>=? ORDER BY flow_id", (cutoff,))]

    def finish(self, snapshot_id, status, receipt, flow_ids=(), now=None):
        with self.db:
            self.db.execute("UPDATE jobs SET status=?,receipt=? WHERE snapshot_id=?",
                            (status, json.dumps(receipt), snapshot_id))
            if status in {"promoted", "retained", "rejected", "demo"}:
                self.db.executemany("UPDATE flows SET consumed=1 WHERE flow_id=?", [(key,) for key in flow_ids])
                self.db.execute("INSERT OR REPLACE INTO meta VALUES ('last_completed',?)",
                                (json.dumps(time.time() if now is None else now),))


def normalized_record(record):
    required = ("uid", "ts", "id.orig_h", "id.resp_h", "id.orig_p", "id.resp_p", "proto", "conn_state")
    if any(record.get(key) is None for key in required):
        raise ValueError("Incomplete Zeek connection identity")
    out = dict(record)
    for key in ("duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts"):
        out[key] = float(out.get(key) or 0)
        if not math.isfinite(out[key]) or out[key] < 0:
            raise ValueError(f"Invalid Zeek {key}")
    if not math.isfinite(float(out["ts"])):
        raise ValueError("Invalid Zeek timestamp")
    out["ts"] = float(out["ts"])
    for key in ("id.orig_p", "id.resp_p"):
        value = float(out[key])
        if not math.isfinite(value) or not value.is_integer() or not 0 <= value <= 65535:
            raise ValueError(f"Invalid Zeek port: {key}")
        out[key] = int(value)
    if not isinstance(out["uid"], str) or not out["uid"]:
        raise ValueError("Zeek UID must be a nonempty string")
    out["service"] = out.get("service") or "-"
    return out


def flow_identity(record):
    # Exclude Zeek UID and derived window counts: overlapping captures of an
    # identical connection must not land in opposing evaluation partitions.
    keys = ("ts", "id.orig_h", "id.resp_h", "id.orig_p", "id.resp_p", "proto",
            "duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts")
    return fingerprint({key: record[key] for key in keys})


def inference_frame(features, cfg):
    out = features.drop(columns=["Label", *cfg["data"]["drop_columns"]], errors="ignore").copy()
    out[cfg["data"]["float_columns"]] = out[cfg["data"]["float_columns"]].astype("float64")
    numeric = out.select_dtypes(include="number")
    if out.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Invalid inference features")
    return out


def predictions(model, features):
    labels = np.asarray(model.predict(features))
    probabilities = attack_probabilities(model, features)
    if labels.shape != (len(features),) or probabilities.shape != labels.shape:
        raise ValueError("Prediction shape differs from flow count")
    if not set(labels.tolist()) <= {0, 1} or not np.isfinite(probabilities).all():
        raise ValueError("Invalid model predictions")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Invalid model probabilities")
    return labels, probabilities


class ActiveModel:
    def __init__(self, name, client=None, loader=None):
        self.name = name
        self.client = client or mlflow.MlflowClient()
        self.loader = loader or mlflow.pyfunc.load_model
        self.version = None
        self.model = None

    def refresh(self, sample=None):
        version = str(self.client.get_model_version_by_alias(self.name, "champion").version)
        if version == self.version:
            return False
        candidate = self.loader(f"models:/{self.name}/{version}")
        if sample is not None and len(sample):
            predictions(candidate, sample)
        elif self.model is not None:
            # Do not replace a healthy loaded model without a feature check.
            return False
        self.model, self.version = candidate, version
        LOG.info("Application now uses %s champion v%s", self.name, version)
        return True


def ingest_log(state, path, active, cfg, now=None):
    """Consume complete JSON records; cursor and predictions commit together."""
    path = Path(path).resolve()
    if not path.exists():
        return 0
    cursor = state.db.execute("SELECT offset FROM cursors WHERE path=?", (str(path),)).fetchone()
    offset = cursor[0] if cursor else 0
    if path.stat().st_size < offset:
        raise ValueError(f"Capture log was truncated: {path}")
    records, identities, seen = [], [], set()
    with path.open("rb") as handle:
        handle.seek(offset)
        for _ in range(1000):
            position = handle.tell()
            line = handle.readline()
            if not line or not line.endswith(b"\n"):
                handle.seek(position)
                break
            if not line.strip() or line.startswith(b"#"):
                continue
            record = normalized_record(json.loads(line))
            identity = flow_identity(record)
            if identity not in seen and not state.db.execute(
                    "SELECT 1 FROM flows WHERE flow_id=?", (identity,)).fetchone():
                seen.add(identity)
                records.append(record)
                identities.append(identity)
        end = handle.tell()
    if not records:
        with state.db:
            state.db.execute("INSERT OR REPLACE INTO cursors VALUES (?,?)", (str(path), end))
        return 0
    previous = [json.loads(row[0]) for row in state.db.execute(
        "SELECT raw FROM flows ORDER BY rowid DESC LIMIT 100")][::-1]
    mapped = map_zeek_to_unsw_schema(pd.DataFrame(previous + records)).tail(len(records)).reset_index(drop=True)
    features = inference_frame(mapped, cfg["train"])
    try:
        active.refresh(features.head(5))
    except Exception:
        if active.model is None:
            raise
        LOG.exception("Champion reload failed; retaining loaded v%s", active.version)
    predicted, probabilities = predictions(active.model, features)
    rows = mapped.drop(columns="Label").to_dict("records")
    now = time.time() if now is None else now
    with state.db:
        for key, raw, frame, label, probability in zip(identities, records, rows, predicted, probabilities):
            state.db.execute(
                "INSERT INTO flows(flow_id,capture_id,uid,observed,raw,features,prediction,probability,version,holdout) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (key, path.parent.name, raw["uid"], now, json.dumps(raw), json.dumps(frame),
                 int(label), float(probability), active.version, int(int(key[:8], 16) % 5 == 0)))
        state.db.execute("INSERT OR REPLACE INTO cursors VALUES (?,?)", (str(path), end))
    for raw, label, probability in zip(records, predicted, probabilities):
        if label == 1 and probability >= cfg["runtime"]["alert_probability"]:
            LOG.warning("SUSPECTED_ATTACK capture_id=%s uid=%s src=%s:%s dst=%s:%s probability=%.4f model=v%s",
                        path.parent.name, raw["uid"], raw["id.orig_h"], raw["id.orig_p"],
                        raw["id.resp_h"], raw["id.resp_p"], probability, active.version)
    LOG.info("Predicted %d new flows; capture_id=%s model=v%s", len(records), path.parent.name, active.version)
    return len(records)


def psi(reference, current):
    """Quantile-bin PSI, including categorical values and out-of-range bins."""
    if pd.api.types.is_numeric_dtype(reference):
        edges = np.unique(np.quantile(reference.astype(float), np.linspace(0, 1, 11)))
        # A constant baseline still needs a bin separating shifted observations.
        if len(edges) == 1:
            edges = np.array([-np.inf, edges[0] - 1e-9, edges[0] + 1e-9, np.inf])
        else:
            edges = np.r_[-np.inf, edges[1:-1], np.inf]
        expected = np.histogram(reference, bins=edges)[0].astype(float)
        observed = np.histogram(current, bins=edges)[0].astype(float)
    else:
        a, b = reference.astype(str).value_counts(), current.astype(str).value_counts()
        categories = a.index.union(b.index)
        expected, observed = a.reindex(categories, fill_value=0).to_numpy(), b.reindex(categories, fill_value=0).to_numpy()
    a = np.clip(expected / expected.sum(), 1e-6, 1)
    b = np.clip(observed / observed.sum(), 1e-6, 1)
    return float(np.sum((b - a) * np.log(b / a)))


def update_drift(state, runtime):
    policy = runtime["drift"]
    count = policy["window_rows"]
    last = state.get("drift_rowid", 0)
    rows = state.db.execute("SELECT rowid,features FROM flows WHERE rowid>? ORDER BY rowid LIMIT ?",
                            (last, count)).fetchall()
    if len(rows) < count:
        return state.get("drift", {"sustained": False})
    current = pd.DataFrame([json.loads(row["features"]) for row in rows])
    columns = [name for name in current if name not in {"Stime", "Ltime"}]
    reference = state.get("drift_reference")
    if reference is None:
        # Baseline is live traffic, not UNSW: dataset-origin shift is not proof
        # of new attacks. This baseline needs operator calibration before use.
        state.put("drift_reference", current[columns].to_dict("list"))
        result = {"sustained": False, "streak": 0, "baseline": True}
    else:
        reference = pd.DataFrame(reference)
        scores = {name: psi(reference[name], current[name]) for name in columns}
        fraction = sum(value >= policy["psi_threshold"] for value in scores.values()) / len(scores)
        streak = state.get("drift", {}).get("streak", 0) + 1 if fraction >= policy["feature_fraction"] else 0
        result = {"sustained": streak >= policy["consecutive_windows"], "streak": streak,
                  "fraction": fraction, "psi": scores}
        LOG.info("Drift monitoring: %s", json.dumps(result))
    state.put("drift_rowid", rows[-1]["rowid"])
    state.put("drift", result)
    return result


def frames_for_training(state, runtime, now):
    rows = state.labeled(now, runtime)
    fresh = [row for row in rows if not row["consumed"]]
    if len(fresh) < runtime["min_new_labeled"]:
        return None, f"need {runtime['min_new_labeled']} new verified flows; have {len(fresh)}"
    evaluation = [row for row in fresh if row["holdout"]]
    training = [row for row in rows if not row["holdout"]]
    for subset, minimum in ((training, runtime["min_train_per_class"]), (evaluation, runtime["min_eval_per_class"])):
        if any(sum(row["label"] == label for row in subset) < minimum for label in (0, 1)):
            return None, "insufficient verified Normal/Attack examples in training or holdout"
    # Older reviewed training flows can provide bounded replay; holdouts are
    # permanently excluded. Repeated input does not count as new trigger data.
    replay_count = int(len(training) * runtime["replay_fraction"] / (1 - runtime["replay_fraction"]))
    cutoff = now - runtime["lookback_days"] * DAY
    replay = state.db.execute(
        "SELECT * FROM flows WHERE label IS NOT NULL AND holdout=0 AND consumed=1 AND observed<? "
        "ORDER BY flow_id LIMIT ?", (cutoff, replay_count)).fetchall()
    training += [dict(row) for row in replay]
    if len(training) > runtime["max_train_rows"]:
        # Deterministic, proportional sampling in each class.
        selected = []
        normal_count = sum(row["label"] == 0 for row in training)
        normal_limit = max(runtime["min_train_per_class"], min(
            runtime["max_train_rows"] - runtime["min_train_per_class"],
            int(runtime["max_train_rows"] * normal_count / len(training))))
        for label, size in ((0, normal_limit), (1, runtime["max_train_rows"] - normal_limit)):
            group = [row for row in training if row["label"] == label]
            selected.extend(group[:size])
        training = selected
    def frame(subset):
        return pd.DataFrame([{**json.loads(row["features"]), "Label": row["label"]} for row in subset])
    train_frame, eval_frame = frame(training), frame(evaluation)
    if np.isin(row_hashes(train_frame, "Label"), row_hashes(eval_frame, "Label")).any():
        raise ValueError("Live training and comparison snapshots overlap")
    identity = fingerprint({"training": train_frame.to_dict("records"), "evaluation": eval_frame.to_dict("records")})
    return {"id": identity, "training": train_frame, "evaluation": eval_frame,
            "flow_ids": [row["flow_id"] for row in fresh]}, "ready"


def trigger(state, cfg, now=None):
    now = time.time() if now is None else now
    runtime = cfg["runtime"]
    latest = state.db.execute("SELECT MAX(started) FROM jobs").fetchone()[0]
    if latest is not None and now - latest < runtime["cooldown_seconds"]:
        return None, "training cooldown"
    scheduled = now - state.get("last_completed") >= runtime["interval_seconds"]
    drifted = runtime["drift"]["trigger_enabled"] and state.get("drift", {}).get("sustained", False)
    if not scheduled and not drifted:
        return None, "waiting for schedule (drift is monitoring-only unless enabled)"
    result, reason = frames_for_training(state, runtime, now)
    if result and state.db.execute("SELECT 1 FROM jobs WHERE snapshot_id=?", (result["id"],)).fetchone():
        return None, "this exact snapshot was already attempted; new verified data is required"
    return result, reason


class CaptureError(RuntimeError):
    """A capture failure whose diagnostic can be shown directly by the CLI."""


def capture_error(returncode, logfile, executable):
    logfile = Path(logfile)
    try:
        with logfile.open("rb") as handle:
            handle.seek(max(0, logfile.stat().st_size - 8192))
            details = handle.read().decode("utf-8", errors="replace").strip()
    except OSError:
        details = "No process log could be read."
    message = f"Zeek exited ({returncode}). Log: {logfile}\n{details}"
    if any(marker in details.lower() for marker in (
            "cap_net_raw", "attempt to create packet socket", "permission to capture")):
        message += (
            "\nZeek needs packet-capture permissions. Run this setup command once:\n"
            f"  sudo setcap cap_net_raw,cap_net_admin=ep {shlex.quote(str(executable))}\n"
            "Then rerun the same python run.py command as your regular user."
        )
    return CaptureError(message)


def stop_capture(process):
    if process is not None and process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise RuntimeError("Zeek did not stop gracefully; training deferred")


def process_identity(pid):
    """Linux boot/start identity prevents signaling an unrelated reused PID."""
    proc = Path("/proc") / str(pid)
    try:
        fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {"pid": pid, "started": fields[19],
                "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}
    except FileNotFoundError:
        return None


def recover_capture(state):
    saved = state.get("capture_process")
    if saved and process_identity(saved["pid"]) == saved:
        LOG.warning("Stopping the capture left by the interrupted runner: pid=%s", saved["pid"])
        os.kill(saved["pid"], signal.SIGINT)
        deadline = time.monotonic() + 15
        while process_identity(saved["pid"]) == saved:
            if time.monotonic() >= deadline:
                # Do not silently accept potentially incomplete final logs.
                raise RuntimeError("Previous capture did not stop; inspect it before restarting")
            time.sleep(.1)
    state.put("capture_process", None)


def dvc_snapshot(paths, push=True):
    command = [sys.executable, "-m", "dvc"]
    subprocess.run([*command, "add", *map(str, paths)], check=True, cwd=BASE_PATH)
    if push:
        subprocess.run([*command, "push", *(str(path) + ".dvc" for path in paths)], check=True, cwd=BASE_PATH)


def promote(client, name, version, previous):
    """Preserve the running model until registry updates and checks succeed."""
    if str(client.get_model_version_by_alias(name, "champion").version) != str(previous):
        raise ValueError("Champion changed during training; comparison must be repeated")
    try:
        client.transition_model_version_stage(name, version, "Production", archive_existing_versions=True)
        client.set_registered_model_alias(name, "champion", version)
        if str(client.get_model_version_by_alias(name, "champion").version) != str(version):
            raise RuntimeError("Champion alias verification failed")
        if client.get_model_version(name, version).current_stage != "Production":
            raise RuntimeError("Production stage verification failed")
        # Another workflow may have registered a newer challenger meanwhile.
        if str(client.get_model_version_by_alias(name, "challenger").version) == str(version):
            client.delete_registered_model_alias(name, "challenger")
    except Exception:
        # The application still holds the old object. If storage is unreachable,
        # rollback can also fail; retain evidence and fail closed on restart.
        try:
            client.transition_model_version_stage(name, version, "Staging", archive_existing_versions=False)
            client.transition_model_version_stage(name, previous, "Production", archive_existing_versions=False)
            client.set_registered_model_alias(name, "champion", previous)
            client.set_registered_model_alias(name, "challenger", version)
        except Exception:
            LOG.exception("Registry rollback needs inspection; loaded champion was retained")
        raise


def retrain(state, snapshot, settings_cfg, active, now=None):
    from evaluate_model import evaluate
    from register_validated_model import register_validated_model
    from set_champion import score, verdict
    from train import train_model

    now = time.time() if now is None else now
    runtime = settings_cfg["runtime"]
    cfg = copy.deepcopy(settings_cfg["train"])
    cfg["mlflow"].update(register=False, serving_model_name=runtime["candidate_model_name"])
    identifier = snapshot["id"]
    directory = BASE_PATH / "data/live" / identifier
    directory.mkdir(parents=True, exist_ok=True)
    work = BASE_PATH / runtime["state_dir"] / "jobs" / identifier
    work.mkdir(parents=True, exist_ok=True)
    with state.db:
        state.db.execute("INSERT INTO jobs VALUES (?,?,?,?)", (identifier, now, "running", "{}"))
    receipt = {"snapshot_id": identifier, "previous_champion": active.version, "passed": False}
    try:
        training, evaluation = directory / "training.csv", directory / "evaluation.csv"
        snapshot["training"].to_csv(training, index=False)
        snapshot["evaluation"].to_csv(evaluation, index=False)
        dvc_snapshot([training, evaluation])
        cfg["data"]["path"] = training.relative_to(BASE_PATH).as_posix()
        cfg["validation"].update(source="external_file", data_path=evaluation.relative_to(BASE_PATH).as_posix(),
                                 data_md5=file_md5(evaluation))
        write_json(directory / "data_validation.json", check_datasets(cfg))
        manifest = train_model(cfg, directory / "training_manifest.json", work / "artifacts",
                               directory / "train_metrics.json")
        validation = evaluate(manifest, cfg)
        write_json(directory / "validation.json", validation)
        if not validation["passed"]:
            receipt.update(reason="absolute validation gate failed", validation=validation)
            status = "rejected"
        else:
            registration = register_validated_model(manifest, validation, cfg)
            write_json(directory / "registration.json", registration)
            X, y = prepare_frame(snapshot["evaluation"], cfg["data"])
            comparison = {"champion": score(active.model, X, y), "challenger": validation["metrics"]}
            gate = {**cfg["promote"], "min_gain": runtime["min_recall_gain"],
                    "max_guard_drop": runtime["max_f1_drop"]}
            passed = verdict(comparison, gate)
            receipt.update(comparison=comparison, policy=gate, registration=registration,
                           passed=passed, auto_promote=runtime["auto_promote"],
                           recall_gain=comparison["challenger"]["recall"] - comparison["champion"]["recall"],
                           f1_change=comparison["challenger"]["f1"] - comparison["champion"]["f1"])
            if passed and runtime["auto_promote"]:
                version = registration["version"]
                candidate = active.loader(f"models:/{active.name}/{version}")
                predictions(candidate, X.head(5))
                # Preserve a DVC-backed copy before changing the active alias.
                exported = mlflow.artifacts.download_artifacts(
                    artifact_uri=f"models:/{active.name}/{version}", dst_path=str(directory / "export"))
                dvc_snapshot([Path(exported)])
                state.put("promotion_pending", {"name": active.name, "previous": active.version,
                                                "candidate": str(version)})
                promote(active.client, active.name, version, active.version)
                active.model, active.version = candidate, str(version)
                receipt.update(active_version=active.version, exported_model=str(exported))
                state.put("active_model", {"name": active.name, "version": active.version})
                state.put("promotion_pending", None)
                status = "promoted"
            else:
                status = "demo" if not runtime["auto_promote"] else "retained"
                receipt["reason"] = "demo never promotes" if status == "demo" else "relative promotion gate failed"
        state.finish(identifier, status, receipt, snapshot["flow_ids"], now=now)
        # Only completed jobs refresh the live drift baseline.
        state.put("drift_reference", snapshot["training"].drop(columns=["Label", "Stime", "Ltime"], errors="ignore")
                  .head(runtime["drift"]["window_rows"]).to_dict("list"))
        state.put("drift", {"sustained": False, "streak": 0})
    except Exception as error:
        receipt.update(passed=False, reason=str(error))
        pending = state.get("promotion_pending")
        if pending:
            try:
                if str(active.client.get_model_version_by_alias(active.name, "champion").version) == pending["previous"]:
                    state.put("promotion_pending", None)
            except Exception:
                LOG.exception("Cannot confirm registry rollback; pending promotion requires reconciliation")
        state.finish(identifier, "failed", receipt)
        LOG.exception("Retraining failed; retaining the loaded champion")
    write_json(directory / "decision.json", receipt)
    LOG.info("Training decision: %s", json.dumps(receipt))
    return receipt
