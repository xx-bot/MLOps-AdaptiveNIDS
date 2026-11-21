#!/usr/bin/env python3
"""Run Zeek inference and retrain from independently verified live labels."""

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path[:0] = [str(SRC), str(SRC / "production")]

import mlflow

from capture import find_zeek_binary, get_available_interfaces, get_next_numbered_dir
from config import BASE_PATH, resolve_tracking_uri
from live_runtime import (ActiveModel, CaptureError, State, capture_error, ingest_log, retrain, runtime_lock,
                          process_identity, recover_capture, settings, stop_capture,
                          trigger, update_drift)

LOG = logging.getLogger("live-nids")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", "-i", help="interface to capture (required unless --status)")
    parser.add_argument("--demo", action="store_true", help="60-second schedule, 30 verified flows; never promotes")
    parser.add_argument("--labels", help="trusted CSV with capture_id,uid,Label; may be updated while running")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="root setting, e.g. runtime.poll_seconds=2")
    parser.add_argument("--status", action="store_true", help="show state without starting capture or training")
    args = parser.parse_args()
    cfg = settings(args.overrides, args.demo)
    runtime = cfg["runtime"]
    directory = BASE_PATH / runtime["state_dir"]
    if args.status:
        import sqlite3
        database = directory / "state.db"
        if not database.exists():
            print("No runtime state yet.")
            return
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
            print("flows, verified labels:", db.execute("SELECT COUNT(*),COUNT(label) FROM flows").fetchone())
            for row in db.execute("SELECT snapshot_id,status FROM jobs ORDER BY started DESC LIMIT 5"):
                print(row)
            pending = db.execute("SELECT value FROM meta WHERE key='promotion_pending'").fetchone()
            if pending and pending[0] != 'null':
                print("Unfinished promotion:", pending[0])
        return
    if not args.interface or args.interface not in get_available_interfaces():
        parser.error("choose an existing --interface: " + ", ".join(get_available_interfaces()))
    zeek = find_zeek_binary()
    if zeek is None:
        parser.error("Zeek was not found")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg["train"]["mlflow"]["tracking_uri"]))
    with runtime_lock(directory):
        state = State(directory / "state.db")
        active = ActiveModel(cfg["train"]["mlflow"]["serving_model_name"])
        process, stderr = None, None
        drain_on_exit = False
        try:
            recover_capture(state)
            pending = state.get("promotion_pending")
            if pending:
                actual = str(active.client.get_model_version_by_alias(active.name, "champion").version)
                if actual != pending["previous"]:
                    raise RuntimeError("Unfinished promotion requires registry inspection; see --status and docs/live-runtime.md")
                state.put("promotion_pending", None)
            active.refresh()
            # Consume complete records left by an interrupted previous session.
            paths = [Path(row[0]) for row in state.db.execute("SELECT path FROM cursors")]
            for path in paths:
                while ingest_log(state, path, active, cfg):
                    pass
            while True:
                if process is None:
                    capture = get_next_numbered_dir(BASE_PATH / "zeek_logs", "demo_" if args.demo else "live_")
                    path = capture / "conn.log"
                    path = path.resolve()
                    with state.db:
                        state.db.execute("INSERT INTO cursors VALUES (?,0)", (str(path),))
                    stderr = (capture / "process.log").open("ab")
                    command = [zeek, "-i", args.interface, "LogAscii::use_json=T",
                               "Log::default_rotation_interval=0secs", "-e",
                               "event zeek_init() { Log::set_buf(Conn::LOG, F); }"]
                    process = subprocess.Popen(command, cwd=capture, stdout=stderr, stderr=stderr)
                    state.put("capture_process", process_identity(process.pid))
                    LOG.info("Starting capture: %s; verified labels: %s", capture.name,
                             args.labels or runtime["labels_csv"])
                if process.poll() is not None:
                    raise capture_error(process.returncode, capture / "process.log", zeek)
                ingest_log(state, path, active, cfg)
                if process.poll() is not None:
                    raise capture_error(process.returncode, capture / "process.log", zeek)
                state.label_file(args.labels or BASE_PATH / runtime["labels_csv"])
                update_drift(state, runtime)
                snapshot, reason = trigger(state, cfg)
                previous_reason = state.get("waiting_reason")
                if reason != previous_reason:
                    LOG.info("Retraining readiness: %s", reason)
                    state.put("waiting_reason", reason)
                if snapshot:
                    stop_capture(process)
                    state.put("capture_process", None)
                    process = None
                    stderr.close()
                    stderr = None
                    while ingest_log(state, path, active, cfg):
                        pass
                    state.label_file(args.labels or BASE_PATH / runtime["labels_csv"])
                    # Freeze a fresh snapshot after Zeek has flushed final flows.
                    snapshot, _ = trigger(state, cfg)
                    if snapshot:
                        retrain(state, snapshot, cfg, active)
                time.sleep(runtime["poll_seconds"])
        except KeyboardInterrupt:
            LOG.info("Stopping capture; Ctrl+C does not force retraining")
            drain_on_exit = True
        except CaptureError as error:
            LOG.error("%s", error)
            return 1
        finally:
            try:
                stop_capture(process)
                state.put("capture_process", None)
                # Failed inference leaves its cursor unchanged. Recover it on
                # the next start instead of repeating the error in cleanup.
                if drain_on_exit and 'path' in locals():
                    while ingest_log(state, path, active, cfg):
                        pass
            finally:
                if stderr:
                    stderr.close()
                state.close()


if __name__ == "__main__":
    raise SystemExit(main())
