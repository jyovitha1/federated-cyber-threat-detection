"""Central configuration for FEDSHIELD."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

APP_NAME = "FEDSHIELD"
APP_TAGLINE = "Federated Threat Intelligence Platform"
APP_VERSION = "1.0.0"

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
SYNTHETIC_DIR = RAW_DIR / "synthetic"
CICIDS_DIR = RAW_DIR / "cicids2017"
UNSW_DIR = RAW_DIR / "unsw-nb15"
PROCESSED_DIR = DATA_DIR / "processed"
AUDIT_DIR = DATA_DIR / "audit"

STORAGE_DIR = BASE_DIR / "storage"
DB_PATH = Path(os.getenv("FEDSHIELD_DB", STORAGE_DIR / "fedsentinel.db"))
MODELS_DIR = STORAGE_DIR / "models"
LOCAL_MODELS_DIR = MODELS_DIR / "local"
RUNS_DIR = STORAGE_DIR / "runs"
LOGS_DIR = STORAGE_DIR / "logs"

#: Latest global model, written by the Flower server and read by the detection
#: service.  The raw datasets are never read by the server.
GLOBAL_MODEL_PATH = MODELS_DIR / "global_model.pt"
GLOBAL_MODEL_META = MODELS_DIR / "global_model.json"

FL_HOST = os.getenv("FEDSHIELD_FL_HOST", "127.0.0.1")
FL_PORT = int(os.getenv("FEDSHIELD_FL_PORT", "9095"))
FL_SERVER_ADDRESS = f"{FL_HOST}:{FL_PORT}"

DEFAULT_ROUNDS = int(os.getenv("FEDSHIELD_ROUNDS", "5"))
DEFAULT_LOCAL_EPOCHS = int(os.getenv("FEDSHIELD_LOCAL_EPOCHS", "3"))
DEFAULT_BATCH_SIZE = int(os.getenv("FEDSHIELD_BATCH_SIZE", "128"))
DEFAULT_LEARNING_RATE = float(os.getenv("FEDSHIELD_LR", "0.001"))

MAX_DETECTION_HISTORY = 5000


def ensure_directories() -> None:
    for path in (
        DATA_DIR, RAW_DIR, SYNTHETIC_DIR, CICIDS_DIR, UNSW_DIR, PROCESSED_DIR,
        AUDIT_DIR, STORAGE_DIR, MODELS_DIR, LOCAL_MODELS_DIR, RUNS_DIR, LOGS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
