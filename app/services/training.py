"""
Federated training orchestration.

One click on the dashboard launches a real Flower deployment on localhost:
one gRPC server subprocess and one client subprocess per organization.  Raw
data stays inside each client process; only serialized model parameters and
metrics cross the gRPC boundary.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from app import repository
from app.config import (
    BASE_DIR, DEFAULT_BATCH_SIZE, DEFAULT_LEARNING_RATE, DEFAULT_LOCAL_EPOCHS,
    DEFAULT_ROUNDS, FL_HOST, LOGS_DIR, RUNS_DIR, ensure_directories,
)
from app.database import utc_now
from app.services import datasets as dataset_service

SERVER_SCRIPT = BASE_DIR / "scripts" / "fl_server.py"
CLIENT_SCRIPT = BASE_DIR / "scripts" / "fl_client.py"
BASELINE_SCRIPT = BASE_DIR / "scripts" / "train_local.py"

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _free_port(host: str = FL_HOST) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _tail(path: Path, lines: int = 30) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        return "\n".join(content[-lines:])
    except OSError:
        return ""


class TrainingManager:
    """Single active training job at a time (baseline or federated)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._active_run_id: Optional[int] = None
        self._stage = "idle"
        self._cancel = threading.Event()
        self._started: Optional[float] = None
        self._processes: List[dict] = []
        self._log_handles: List = []

    # -- public API ---------------------------------------------------------
    def is_busy(self) -> bool:
        with self._lock:
            return self._active_run_id is not None

    def status(self) -> dict:
        with self._lock:
            run_id = self._active_run_id
            stage = self._stage
            started = self._started
            processes = [
                {"pid": p["proc"].pid, "role": p["role"],
                 "alive": p["proc"].poll() is None}
                for p in self._processes
            ]
        run = repository.get_run(run_id) if run_id else None
        return {
            "active": run_id is not None,
            "run_id": run_id,
            "stage": stage,
            "elapsed_seconds": round(time.time() - started, 1) if started else 0,
            "processes": processes,
            "run": run,
            "events": repository.list_events(run_id, limit=120) if run_id else [],
        }

    def start_baseline(self, epochs: int = 8) -> int:
        self._validate_epochs(epochs)
        self._assert_idle()
        dataset_service.ensure_all_ready()
        run_id = repository.create_run(
            kind="local_baseline", rounds_requested=0, local_epochs=epochs,
            batch_size=DEFAULT_BATCH_SIZE, learning_rate=DEFAULT_LEARNING_RATE,
            config={"description": "Standalone local-only baseline models"},
            mode="local-process", server_address="",
        )
        self._begin(run_id, "baseline")
        self._thread = threading.Thread(
            target=self._baseline_entry, args=(run_id, epochs), daemon=True,
            name=f"baseline-{run_id}",
        )
        self._thread.start()
        return run_id

    def start_federated(
        self,
        rounds: int = DEFAULT_ROUNDS,
        local_epochs: int = DEFAULT_LOCAL_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        learning_rate: float = DEFAULT_LEARNING_RATE,
    ) -> int:
        self._validate_federated(rounds, local_epochs, batch_size, learning_rate)
        self._assert_idle()
        dataset_service.ensure_all_ready()
        config = {
            "rounds": rounds, "local_epochs": local_epochs,
            "batch_size": batch_size, "learning_rate": learning_rate,
            "strategy": "FedAvg (weighted by local sample count)",
        }
        run_id = repository.create_run(
            kind="federated", rounds_requested=rounds, local_epochs=local_epochs,
            batch_size=batch_size, learning_rate=learning_rate, config=config,
        )
        self._begin(run_id, "starting")
        self._thread = threading.Thread(
            target=self._federated_entry, args=(run_id, config), daemon=True,
            name=f"federated-{run_id}",
        )
        self._thread.start()
        return run_id

    def start_quickstart(
        self,
        rounds: int = DEFAULT_ROUNDS,
        baseline_epochs: int = 8,
        local_epochs: int = DEFAULT_LOCAL_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        learning_rate: float = DEFAULT_LEARNING_RATE,
    ) -> dict:
        self._validate_federated(rounds, local_epochs, batch_size, learning_rate)
        self._validate_epochs(baseline_epochs)
        self._assert_idle()
        dataset_service.ensure_all_ready()
        baseline_run = repository.create_run(
            kind="local_baseline", rounds_requested=0, local_epochs=baseline_epochs,
            batch_size=DEFAULT_BATCH_SIZE, learning_rate=DEFAULT_LEARNING_RATE,
            config={"description": "Standalone local-only baseline (demo quickstart)"},
            mode="local-process",
        )
        fed_run = repository.create_run(
            kind="federated", rounds_requested=rounds, local_epochs=local_epochs,
            batch_size=batch_size, learning_rate=learning_rate,
            config={
                "rounds": rounds, "local_epochs": local_epochs,
                "batch_size": batch_size, "learning_rate": learning_rate,
                "strategy": "FedAvg", "part_of_demo": True,
            },
        )
        self._begin(baseline_run, "baseline")
        self._thread = threading.Thread(
            target=self._quickstart_entry,
            args=(baseline_run, fed_run, baseline_epochs,
                  {"rounds": rounds, "local_epochs": local_epochs,
                   "batch_size": batch_size, "learning_rate": learning_rate}),
            daemon=True, name=f"quickstart-{baseline_run}",
        )
        self._thread.start()
        return {"baseline_run_id": baseline_run, "federated_run_id": fed_run}

    def cancel(self) -> bool:
        with self._lock:
            if self._active_run_id is None:
                return False
            self._cancel.set()
            self._stage = "cancelling"
            run_id = self._active_run_id
            processes = list(self._processes)
        repository.add_event(run_id, "Cancellation requested by administrator", level="warning")
        for proc in processes:
            self._terminate(proc["proc"])
        return True

    def recover_stale_runs(self) -> None:
        with repository.db() as conn:
            stale = conn.execute(
                "SELECT id FROM training_runs WHERE status IN ('queued','starting','running','cancelling')"
            ).fetchall()
            for row in stale:
                conn.execute(
                    "UPDATE training_runs SET status='interrupted', error=?, finished_at=? WHERE id=?",
                    ("Server restarted while the run was active", utc_now(), row["id"]),
                )
        for org in repository.list_organizations():
            if org.get("status") in ("training", "preparing") and org.get("total_samples"):
                repository.update_org_status(org["id"], "ready")

    # -- internals ----------------------------------------------------------
    def _assert_idle(self) -> None:
        with self._lock:
            if self._active_run_id is not None:
                raise RuntimeError("A training job is already running. Wait for it to finish or cancel it.")

    def _begin(self, run_id: int, stage: str) -> None:
        with self._lock:
            self._active_run_id = run_id
            self._stage = stage
            self._started = time.time()
            self._cancel.clear()
            self._processes = []
            self._log_handles = []

    def _finish(self) -> None:
        with self._lock:
            for handle in self._log_handles:
                try:
                    handle.close()
                except Exception:
                    pass
            self._log_handles = []
            self._processes = []
            self._active_run_id = None
            self._stage = "idle"
            self._started = None

    def _validate_epochs(self, epochs: int) -> None:
        if not 1 <= int(epochs) <= 30:
            raise ValueError("epochs must be between 1 and 30")

    def _validate_federated(self, rounds: int, local_epochs: int, batch_size: int, lr: float) -> None:
        if not 1 <= int(rounds) <= 20:
            raise ValueError("rounds must be between 1 and 20")
        self._validate_epochs(local_epochs)
        if not 16 <= int(batch_size) <= 1024:
            raise ValueError("batch_size must be between 16 and 1024")
        if not 1e-5 <= float(lr) <= 0.1:
            raise ValueError("learning_rate must be between 1e-5 and 0.1")

    def _spawn(self, role: str, cmd: List[str], log_path: Path) -> subprocess.Popen:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(log_path, "a", encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(BASE_DIR) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.Popen(
            cmd, cwd=str(BASE_DIR), env=env, stdout=handle,
            stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW,
        )
        with self._lock:
            self._processes.append({"proc": proc, "role": role, "log": log_path})
            self._log_handles.append(handle)
        return proc

    def _terminate(self, proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=6)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _wait_for_server(self, proc: subprocess.Popen, host: str, port: int,
                         timeout: float = 45.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._cancel.is_set():
                return False
            if proc.poll() is not None:
                return False
            try:
                with socket.create_connection((host, port), timeout=0.6):
                    return True
            except OSError:
                time.sleep(0.4)
        return False

    def _mark_cancelled(self, run_id: int, message: str = "Training cancelled by administrator") -> None:
        repository.update_run(run_id, status="cancelled", finished_at=utc_now())
        repository.add_event(run_id, message, level="warning")

    # -- workers ------------------------------------------------------------
    def _baseline_entry(self, run_id: int, epochs: int) -> None:
        try:
            self._run_baseline(run_id, epochs)
        finally:
            self._finish()

    def _federated_entry(self, run_id: int, config: dict) -> None:
        try:
            self._run_federated(run_id, config)
        finally:
            if self._cancel.is_set():
                run = repository.get_run(run_id)
                if run and run.get("status") in ("queued", "starting", "running", "cancelling"):
                    self._mark_cancelled(run_id)
            self._finish()

    def _quickstart_entry(self, baseline_run: int, fed_run: int, baseline_epochs: int,
                          config: dict) -> None:
        try:
            self._run_baseline(baseline_run, baseline_epochs)
            if self._cancel.is_set():
                return
            with self._lock:
                self._active_run_id = fed_run
                self._stage = "queued"
                self._started = time.time()
                self._processes = []
            repository.add_event(fed_run, "Demo quickstart: starting federated training next")
            self._run_federated(fed_run, config)
        finally:
            self._finish()

    def _run_baseline(self, run_id: int, epochs: int) -> None:
        ensure_directories()
        run_dir = RUNS_DIR / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        repository.update_run(run_id, status="running", started_at=utc_now())
        repository.add_event(
            run_id,
            f"Local-only baseline started: {epochs} epochs per organization, "
            f"no data leaves the silo",
        )
        orgs = [o for o in repository.list_organizations() if o.get("status") == "ready"]
        procs: Dict[int, subprocess.Popen] = {}
        for org in orgs:
            log_path = LOGS_DIR / f"run_{run_id}_{org['slug']}_baseline.log"
            cmd = [
                sys.executable, str(BASELINE_SCRIPT),
                "--org-id", str(org["id"]), "--run-id", str(run_id),
                "--epochs", str(epochs),
            ]
            procs[org["id"]] = self._spawn(f"baseline-{org['slug']}", cmd, log_path)

        deadline = time.time() + 600
        while any(p.poll() is None for p in procs.values()):
            if self._cancel.is_set():
                for p in procs.values():
                    self._terminate(p)
                repository.update_run(run_id, status="cancelled", finished_at=utc_now())
                repository.add_event(run_id, "Baseline cancelled by administrator", level="warning")
                return
            if time.time() > deadline:
                for p in procs.values():
                    self._terminate(p)
                repository.update_run(run_id, status="failed", finished_at=utc_now(),
                                      error="Baseline training timed out")
                repository.add_event(run_id, "Baseline training timed out", level="error")
                return
            time.sleep(0.4)

        failures = []
        for org in orgs:
            proc = procs[org["id"]]
            payload_path = run_dir / f"org_{org['slug']}_baseline.json"
            if proc.returncode != 0 or not payload_path.exists():
                failures.append(org["name"])
                repository.add_event(
                    run_id, f"{org['name']}: local baseline failed (exit {proc.returncode})",
                    level="error", org_id=org["id"],
                )
                continue
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            audit = payload.get("audit", {})
            own = payload.get("own_test", {})
            audit["own_test_accuracy"] = own.get("accuracy")
            audit["own_test_f1"] = own.get("f1")
            repository.save_eval(run_id, "local", audit, org_id=org["id"], replace=True)
            repository.add_event(
                run_id,
                f"{org['name']}: local model trained — public-benchmark accuracy "
                f"{audit.get('accuracy', 0):.4f}, own holdout {own.get('accuracy', 0):.4f}",
                org_id=org["id"],
            )

        if failures:
            repository.update_run(run_id, status="failed", finished_at=utc_now(),
                                  error="Baseline failed for: " + ", ".join(failures))
            repository.add_event(run_id, "Local baseline finished with failures", level="error")
        else:
            repository.update_run(run_id, status="completed", rounds_completed=len(orgs),
                                  finished_at=utc_now())
            repository.add_event(
                run_id,
                f"Local baseline complete for {len(orgs)} organizations. "
                f"These stand-alone models are the comparison group for FedAvg.",
            )

    def _run_federated(self, run_id: int, config: dict) -> None:
        ensure_directories()
        run_dir = RUNS_DIR / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        rounds = int(config["rounds"])
        local_epochs = int(config["local_epochs"])
        batch_size = int(config["batch_size"])
        lr = float(config["learning_rate"])
        orgs = [o for o in repository.list_organizations() if o.get("status") == "ready"]
        if len(orgs) < 2:
            repository.update_run(run_id, status="failed", error="Not enough prepared organizations",
                                  finished_at=utc_now())
            repository.add_event(run_id, "Federated training aborted: need at least 2 organizations",
                                 level="error")
            return

        port = _free_port()
        address = f"{FL_HOST}:{port}"
        repository.update_run(run_id, status="starting", started_at=utc_now(), server_address=address)
        repository.add_event(
            run_id,
            f"Launching Flower gRPC server on {address} with {len(orgs)} client processes",
        )
        server_log = LOGS_DIR / f"run_{run_id}_server.log"
        server_cmd = [
            sys.executable, str(SERVER_SCRIPT),
            "--run-id", str(run_id), "--rounds", str(rounds),
            "--host", FL_HOST, "--port", str(port),
            "--local-epochs", str(local_epochs),
            "--batch-size", str(batch_size),
            "--learning-rate", str(lr),
            "--min-clients", str(len(orgs)),
        ]
        server = self._spawn("server", server_cmd, server_log)

        try:
            if not self._wait_for_server(server, FL_HOST, port):
                if self._cancel.is_set():
                    self._mark_cancelled(run_id)
                    return
                message = "Flower server failed to start"
                tail = _tail(server_log)
                repository.update_run(run_id, status="failed", error=message, finished_at=utc_now())
                repository.add_event(run_id, f"{message}. {tail[-500:]}", level="error")
                return

            if self._cancel.is_set():
                self._mark_cancelled(run_id)
                return

            clients = []
            for org in orgs:
                log_path = LOGS_DIR / f"run_{run_id}_{org['slug']}_client.log"
                cmd = [
                    sys.executable, str(CLIENT_SCRIPT),
                    "--org-id", str(org["id"]), "--run-id", str(run_id),
                    "--server", address,
                    "--local-epochs", str(local_epochs),
                    "--batch-size", str(batch_size),
                    "--learning-rate", str(lr),
                ]
                clients.append((org, self._spawn(f"client-{org['slug']}", cmd, log_path)))

            repository.update_run(run_id, status="running")
            repository.add_event(
                run_id,
                f"{len(orgs)} organizations connected. FedAvg aggregation across "
                f"{rounds} rounds has started.",
            )
            with self._lock:
                self._stage = "running"

            deadline = time.time() + max(600, rounds * (local_epochs * 70 + 60) + 180)
            while server.poll() is None:
                if self._cancel.is_set():
                    self._mark_cancelled(run_id)
                    return
                if time.time() > deadline:
                    for _org, proc in clients:
                        self._terminate(proc)
                    self._terminate(server)
                    repository.update_run(
                        run_id, status="failed", finished_at=utc_now(),
                        error="Federated training timed out",
                    )
                    repository.add_event(run_id, "Federated training timed out", level="error")
                    return
                time.sleep(0.5)

            for _org, proc in clients:
                if proc.poll() is None:
                    self._terminate(proc)

            if self._cancel.is_set():
                repository.update_run(run_id, status="cancelled", finished_at=utc_now())
                return

            if server.returncode != 0:
                tail = _tail(server_log)
                repository.update_run(
                    run_id, status="failed", finished_at=utc_now(),
                    error=f"Flower server exited with code {server.returncode}",
                )
                repository.add_event(
                    run_id, f"Federated training failed. Server log tail:\n{tail[-1200:]}",
                    level="error",
                )
                return

            self._finalize_federated(run_id, orgs, run_dir)
        finally:
            for proc in [server] + [p for _o, p in locals().get("clients", [])]:
                self._terminate(proc)

    def _finalize_federated(self, run_id: int, orgs: List[dict], run_dir: Path) -> None:
        rounds = repository.get_rounds(run_id)
        if not rounds:
            repository.update_run(
                run_id, status="failed", finished_at=utc_now(),
                error="Server exited without completing a single round",
            )
            repository.add_event(run_id, "No aggregation rounds completed", level="error")
            return

        for org in orgs:
            global_json = run_dir / f"org_{org['slug']}_global_eval.json"
            local_json = run_dir / f"org_{org['slug']}_local_eval.json"
            if global_json.exists():
                metrics = json.loads(global_json.read_text(encoding="utf-8"))
                repository.save_eval(run_id, "global", metrics, org_id=org["id"], replace=True)
            if local_json.exists():
                metrics = json.loads(local_json.read_text(encoding="utf-8"))
                repository.save_eval(run_id, "local", metrics, org_id=org["id"], replace=True)

        completed_rounds = len(rounds)
        repository.update_run(
            run_id, status="completed", rounds_completed=completed_rounds,
            finished_at=utc_now(), error=None,
        )
        audit = repository.get_evals(run_id, "global_audit")
        acc = audit[-1]["accuracy"] if audit else None
        repository.add_event(
            run_id,
            f"Federated run complete: {completed_rounds} rounds, "
            f"global model accuracy {acc:.4f}" if acc is not None
            else f"Federated run complete: {completed_rounds} rounds",
        )
        summary = {
            "run": repository.get_run(run_id),
            "rounds": rounds,
            "org_rounds": repository.get_org_rounds(run_id),
            "evals": repository.get_evals(run_id),
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float),
                                              encoding="utf-8")


manager = TrainingManager()
