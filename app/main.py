"""
FEDSHIELD FastAPI application: REST API + server-rendered dashboard shell.

The frontend polls the JSON API (no WebSocket needed), which keeps the demo
robust on college lab machines and behind restrictive networks.
"""

from __future__ import annotations

import json
import os
import platform
import sqlite3
import sys
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import flwr
import sklearn
import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import repository
from app.config import (
    APP_NAME, APP_TAGLINE, APP_VERSION, BASE_DIR, DB_PATH, FL_SERVER_ADDRESS,
    GLOBAL_MODEL_META, GLOBAL_MODEL_PATH, LOGS_DIR, MODELS_DIR, ensure_directories,
)
from app.database import init_db, utc_now
from app.schemas import (
    BaselineStart, DatasetSourceRequest, DetectionRequest, FederatedStart,
    OrganizationCreate, QuickstartStart,
)
from app.services import datasets as dataset_service
from app.services.detection import DetectionError, run_detection
from app.services.training import manager

STATIC_DIR = BASE_DIR / "app" / "static"
TEMPLATE_DIR = BASE_DIR / "app" / "templates"
DOCS_DIR = BASE_DIR / "docs"

templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

PAGES = {
    "dashboard": ("Security Operations Center", "Live federated threat intelligence across participating organizations"),
    "organizations": ("Organizations", "Data silos, local datasets and participation status"),
    "training": ("Federated Learning", "Flower server, FedAvg aggregation and live round telemetry"),
    "detection": ("Threat Detection", "Classify network flows with the aggregated global model"),
    "performance": ("Performance Analysis", "Local-only baselines versus the federated global model"),
    "security": ("Security Dashboard", "Detections, threat categories, risk levels and alerts"),
    "architecture": ("System Architecture", "How privacy-preserving collaborative training works"),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_directories()
    init_db()
    manager.recover_stale_runs()
    try:
        dataset_service.bootstrap_data()
    except Exception:  # keep the API alive so the UI can show the failure
        traceback.print_exc()
    url = os.environ.get("FEDSHIELD_URL", "http://127.0.0.1:8000")
    print(f"\n  {APP_NAME} {APP_VERSION} ready -> {url}\n", flush=True)
    yield


app = FastAPI(
    title=f"{APP_NAME} — Federated Cyber Threat Detection",
    description="Privacy-preserving collaborative intrusion detection with Flower + FedAvg + PyTorch",
    version=APP_VERSION,
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if DOCS_DIR.exists():
    app.mount("/documentation", StaticFiles(directory=str(DOCS_DIR), html=False), name="documentation")


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------

def _page(request: Request, name: str, template: str) -> HTMLResponse:
    title, subtitle = PAGES.get(name, ("FEDSHIELD", ""))
    return templates.TemplateResponse(
        request=request,
        name=template,
        context={
            "app_name": APP_NAME,
            "app_tagline": APP_TAGLINE,
            "version": APP_VERSION,
            "active": name,
            "page_title": title,
            "page_subtitle": subtitle,
        },
    )


@app.get("/", response_class=HTMLResponse)
def dashboard_page(request: Request):
    return _page(request, "dashboard", "dashboard.html")


@app.get("/organizations", response_class=HTMLResponse)
def organizations_page(request: Request):
    return _page(request, "organizations", "organizations.html")


@app.get("/training", response_class=HTMLResponse)
def training_page(request: Request):
    return _page(request, "training", "training.html")


@app.get("/detection", response_class=HTMLResponse)
def detection_page(request: Request):
    return _page(request, "detection", "detection.html")


@app.get("/performance", response_class=HTMLResponse)
def performance_page(request: Request):
    return _page(request, "performance", "performance.html")


@app.get("/security", response_class=HTMLResponse)
def security_page(request: Request):
    return _page(request, "security", "security.html")


@app.get("/architecture", response_class=HTMLResponse)
def architecture_page(request: Request):
    return _page(request, "architecture", "architecture.html")


# ---------------------------------------------------------------------------
# overview / system
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok", "app": APP_NAME, "version": APP_VERSION, "time": utc_now()}


@app.get("/api/overview")
def overview():
    payload = repository.overview_payload()
    payload["active_job"] = manager.status() if manager.is_busy() else None
    payload["demo"] = {
        "has_global_model": GLOBAL_MODEL_PATH.exists(),
        "has_baseline": bool(repository.latest_completed_run("local_baseline")),
        "has_federation": bool(repository.latest_completed_run("federated")),
        "server_address": FL_SERVER_ADDRESS,
    }
    return payload


@app.get("/api/system")
def system_info():
    db_size = DB_PATH.stat().st_size if DB_PATH.exists() else 0
    model_meta = {}
    if GLOBAL_MODEL_META.exists():
        try:
            model_meta = json.loads(GLOBAL_MODEL_META.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            model_meta = {}
    orgs = repository.list_organizations()
    return {
        "app": {"name": APP_NAME, "version": APP_VERSION, "tagline": APP_TAGLINE},
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "flwr": flwr.__version__,
            "sklearn": sklearn.__version__,
            "fastapi": __import__("fastapi").__version__,
        },
        "fl": {
            "strategy": "Federated Averaging (FedAvg)",
            "framework": f"Flower {flwr.__version__}",
            "transport": "gRPC on localhost (one server + N clients)",
            "default_address": FL_SERVER_ADDRESS,
            "participating_organizations": len(orgs),
        },
        "storage": {
            "database": str(DB_PATH),
            "database_size_bytes": db_size,
            "global_model": str(GLOBAL_MODEL_PATH),
            "global_model_exists": GLOBAL_MODEL_PATH.exists(),
            "models_dir": str(MODELS_DIR),
            "logs_dir": str(LOGS_DIR),
        },
        "global_model": model_meta,
        "privacy": [
            "Each client loads its dataset from a private silo path; only model tensors are sent.",
            "The server owns no organization dataset and aggregates weights with FedAvg.",
            "Server-side accuracy is measured on a disjoint public audit set, never on client training data.",
            "Detection metrics returned by clients are scalar summaries, never raw records.",
        ],
        "time": utc_now(),
    }


# ---------------------------------------------------------------------------
# organizations
# ---------------------------------------------------------------------------

@app.get("/api/organizations")
def get_organizations():
    return {"organizations": repository.list_organizations()}


@app.get("/api/organizations/{org_id}")
def get_organization_detail(org_id: int):
    detail = repository.organization_detail(org_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Organization not found")
    return detail


@app.post("/api/organizations", status_code=201)
def create_organization(payload: OrganizationCreate):
    colors = ["#38bdf8", "#34d399", "#a78bfa", "#fb923c", "#f472b6", "#facc15"]
    existing = repository.list_organizations()
    color = colors[len(existing) % len(colors)]
    org = repository.create_organization(
        payload.name, payload.sector, payload.description, color
    )
    repository.add_event(None, f"New organization registered: {payload.name}", org_id=org["id"])
    try:
        dataset_service.prepare_organization(org)
    except Exception as exc:  # organization exists; dataset can be retried
        raise HTTPException(status_code=500, detail=f"Organization created but dataset preparation failed: {exc}")
    return repository.get_organization(org["id"])


@app.post("/api/organizations/{org_id}/prepare")
def prepare_organization(org_id: int):
    org = repository.get_organization(org_id)
    if not org:
        raise HTTPException(status_code=404, detail="Organization not found")
    try:
        info = dataset_service.regenerate(org_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"message": "Dataset regenerated", "dataset": info, "organization": repository.get_organization(org_id)}


@app.post("/api/organizations/{org_id}/dataset-source")
def set_dataset_source(org_id: int, payload: DatasetSourceRequest):
    org = repository.get_organization(org_id)
    if not org:
        raise HTTPException(status_code=404, detail="Organization not found")
    if manager.is_busy():
        raise HTTPException(status_code=409, detail="Cannot change datasets while training is running")
    if payload.source_type == "synthetic":
        repository.set_org_data_source(org_id, "synthetic", "")
        info = dataset_service.regenerate(org_id)
        return {"message": "Synthetic dataset regenerated", "dataset": info}
    if not payload.file_path:
        raise HTTPException(status_code=400, detail="file_path is required for real datasets")
    path = Path(payload.file_path)
    if not path.exists() or path.suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="CSV file not found at the supplied path")
    repository.set_org_data_source(org_id, payload.source_type, str(path))
    try:
        info = dataset_service.prepare_organization(repository.get_organization(org_id), force=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Import failed: {exc}")
    return {"message": f"Imported {payload.source_type} dataset", "dataset": info}


@app.delete("/api/organizations/{org_id}")
def delete_organization(org_id: int):
    if manager.is_busy():
        raise HTTPException(status_code=409, detail="Cannot delete organizations while training is running")
    orgs = repository.list_organizations()
    if len(orgs) <= 2:
        raise HTTPException(status_code=400, detail="At least two organizations are required for federated learning")
    org = repository.get_organization(org_id)
    if not org:
        raise HTTPException(status_code=404, detail="Organization not found")
    repository.delete_organization(org_id)
    return {"message": f"Deleted {org['name']}"}


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

@app.post("/api/training/baseline")
def start_baseline(payload: BaselineStart):
    try:
        run_id = manager.start_baseline(epochs=payload.epochs)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"run_id": run_id, "message": "Local baseline training started"}


@app.post("/api/training/federated")
def start_federated(payload: FederatedStart):
    try:
        run_id = manager.start_federated(
            rounds=payload.rounds, local_epochs=payload.local_epochs,
            batch_size=payload.batch_size, learning_rate=payload.learning_rate,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"run_id": run_id, "message": "Federated training started"}


@app.post("/api/training/quickstart")
def start_quickstart(payload: QuickstartStart):
    try:
        runs = manager.start_quickstart(
            rounds=payload.rounds, baseline_epochs=payload.baseline_epochs,
            local_epochs=payload.local_epochs, batch_size=payload.batch_size,
            learning_rate=payload.learning_rate,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"runs": runs, "message": "Demo started: local baseline, then federated training"}


@app.get("/api/training/active")
def active_training():
    if manager.is_busy():
        return manager.status()
    run = repository.get_active_run()
    return {
        "active": bool(run),
        "run_id": run["id"] if run else None,
        "stage": run["status"] if run else "idle",
        "run": run,
        "events": repository.list_events(run["id"], limit=120) if run else [],
        "processes": [],
        "elapsed_seconds": 0,
    }


@app.get("/api/training/runs")
def training_runs(limit: int = Query(default=15, ge=1, le=100)):
    return {"runs": repository.list_runs(limit=limit)}


@app.get("/api/training/runs/{run_id}")
def training_run_detail(run_id: int):
    run = repository.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return {
        "run": run,
        "rounds": repository.get_rounds(run_id),
        "org_rounds": repository.get_org_rounds(run_id),
        "evals": repository.get_evals(run_id),
        "events": repository.list_events(run_id, limit=300),
    }


@app.get("/api/training/runs/{run_id}/logs")
def training_logs(run_id: int):
    files = sorted(LOGS_DIR.glob(f"run_{run_id}_*.log"))
    logs = {}
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            logs[path.name] = "\n".join(lines[-120:])
        except OSError:
            continue
    return {"run_id": run_id, "logs": logs}


@app.post("/api/training/runs/{run_id}/cancel")
def cancel_training(run_id: int):
    if not manager.is_busy():
        raise HTTPException(status_code=404, detail="No training job is currently running")
    if manager.status().get("run_id") != run_id:
        active = manager.status().get("run_id")
        raise HTTPException(status_code=409, detail=f"Run {run_id} is not the active job (active: {active})")
    manager.cancel()
    return {"message": "Cancellation requested"}


# ---------------------------------------------------------------------------
# performance / detection / security
# ---------------------------------------------------------------------------

@app.get("/api/performance")
def performance():
    return repository.performance_payload()


@app.post("/api/detection/run")
def detection_run(payload: DetectionRequest):
    try:
        return run_detection(sample_size=payload.sample_size, org_id=payload.org_id)
    except DetectionError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/detection/summary")
def detection_summary():
    return repository.detection_summary()


@app.get("/api/detection/results")
def detection_results(
    limit: int = Query(default=100, ge=1, le=1000),
    org_id: int | None = None,
    severity: str | None = None,
    attacks_only: bool = False,
    batch_id: str | None = None,
):
    return {
        "detections": repository.list_detections(
            limit=limit, org_id=org_id, severity=severity,
            attacks_only=attacks_only, batch_id=batch_id,
        )
    }


@app.get("/api/security")
def security():
    return repository.security_payload()


@app.get("/api/alerts")
def alerts(limit: int = Query(default=100, ge=1, le=500), status: str | None = None):
    return {"alerts": repository.list_alerts(limit=limit, status=status)}


@app.post("/api/alerts/{alert_id}/acknowledge")
def acknowledge(alert_id: int):
    if not repository.acknowledge_alert(alert_id):
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"message": "Alert acknowledged", "alert_id": alert_id}


@app.get("/api/export/results")
def export_results():
    payload = {
        "exported_at": utc_now(),
        "overview": repository.overview_payload(),
        "performance": repository.performance_payload(),
        "security": repository.security_payload(),
        "system": {
            "app": APP_NAME,
            "version": APP_VERSION,
            "strategy": "FedAvg",
            "framework": f"Flower {flwr.__version__}",
        },
    }
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": 'attachment; filename="fedsentinel_results.json"'},
    )


@app.exception_handler(sqlite3.OperationalError)
async def sqlite_error_handler(request: Request, exc: sqlite3.OperationalError):
    return JSONResponse(status_code=500, content={"detail": f"Database error: {exc}"})
