"""SQLite persistence layer (standard-library sqlite3, no ORM required)."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator

from .config import DB_PATH, ensure_directories

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS organizations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    slug        TEXT NOT NULL UNIQUE,
    name        TEXT NOT NULL,
    sector      TEXT NOT NULL,
    description TEXT,
    color       TEXT NOT NULL DEFAULT '#38bdf8',
    data_source TEXT NOT NULL DEFAULT 'synthetic',
    data_path   TEXT,
    status      TEXT NOT NULL DEFAULT 'not_prepared',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    org_id         INTEGER NOT NULL UNIQUE REFERENCES organizations(id) ON DELETE CASCADE,
    dataset_name   TEXT NOT NULL,
    source_type    TEXT NOT NULL DEFAULT 'synthetic',
    total_samples  INTEGER NOT NULL DEFAULT 0,
    train_samples  INTEGER NOT NULL DEFAULT 0,
    test_samples   INTEGER NOT NULL DEFAULT 0,
    feature_count  INTEGER NOT NULL DEFAULT 0,
    class_count    INTEGER NOT NULL DEFAULT 0,
    class_distribution TEXT NOT NULL DEFAULT '{}',
    train_path     TEXT,
    test_path      TEXT,
    meta_path      TEXT,
    preprocessor_path TEXT,
    prepared_at    TEXT
);

CREATE TABLE IF NOT EXISTS training_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    kind              TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'queued',
    rounds_requested  INTEGER NOT NULL DEFAULT 0,
    rounds_completed  INTEGER NOT NULL DEFAULT 0,
    local_epochs      INTEGER NOT NULL DEFAULT 3,
    batch_size        INTEGER NOT NULL DEFAULT 128,
    learning_rate     REAL NOT NULL DEFAULT 0.001,
    strategy          TEXT NOT NULL DEFAULT 'FedAvg',
    mode              TEXT NOT NULL DEFAULT 'simulated-grpc',
    server_address    TEXT,
    config            TEXT NOT NULL DEFAULT '{}',
    error             TEXT,
    started_at        TEXT,
    finished_at       TEXT,
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rounds (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           INTEGER NOT NULL REFERENCES training_runs(id) ON DELETE CASCADE,
    round            INTEGER NOT NULL,
    global_loss      REAL,
    global_accuracy  REAL,
    global_precision REAL,
    global_recall    REAL,
    global_f1        REAL,
    local_accuracy   REAL,
    duration_ms      INTEGER,
    created_at       TEXT NOT NULL,
    UNIQUE(run_id, round)
);

CREATE TABLE IF NOT EXISTS org_rounds (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL REFERENCES training_runs(id) ON DELETE CASCADE,
    round           INTEGER NOT NULL,
    org_id          INTEGER NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    local_loss      REAL,
    local_accuracy  REAL,
    local_f1        REAL,
    global_loss     REAL,
    global_accuracy REAL,
    global_f1       REAL,
    participants    INTEGER DEFAULT 0,
    samples         INTEGER DEFAULT 0,
    created_at      TEXT NOT NULL,
    UNIQUE(run_id, round, org_id)
);

CREATE TABLE IF NOT EXISTS model_evals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER REFERENCES training_runs(id) ON DELETE CASCADE,
    model_type  TEXT NOT NULL,
    org_id      INTEGER REFERENCES organizations(id) ON DELETE CASCADE,
    accuracy    REAL,
    precision   REAL,
    recall      REAL,
    f1          REAL,
    loss        REAL,
    roc_auc     REAL,
    attack_precision REAL,
    attack_recall    REAL,
    attack_f1        REAL,
    own_test_accuracy REAL,
    own_test_f1      REAL,
    samples     INTEGER,
    per_class   TEXT,
    confusion   TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detections (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id        TEXT NOT NULL,
    run_id          INTEGER REFERENCES training_runs(id) ON DELETE SET NULL,
    org_id          INTEGER NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    flow_id         TEXT,
    src_ip          TEXT,
    dst_ip          TEXT,
    protocol        TEXT,
    predicted_class TEXT NOT NULL,
    actual_label    TEXT,
    confidence      REAL NOT NULL,
    severity        TEXT NOT NULL,
    is_attack       INTEGER NOT NULL,
    threat_score    INTEGER NOT NULL,
    detected_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    org_id       INTEGER NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    batch_id     TEXT,
    severity     TEXT NOT NULL,
    category     TEXT NOT NULL,
    title        TEXT NOT NULL,
    message      TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'open',
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     INTEGER REFERENCES training_runs(id) ON DELETE CASCADE,
    org_id     INTEGER REFERENCES organizations(id) ON DELETE SET NULL,
    level      TEXT NOT NULL DEFAULT 'info',
    message    TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rounds_run ON rounds(run_id);
CREATE INDEX IF NOT EXISTS idx_org_rounds_run ON org_rounds(run_id);
CREATE INDEX IF NOT EXISTS idx_evals_run ON model_evals(run_id);
CREATE INDEX IF NOT EXISTS idx_detections_batch ON detections(batch_id);
CREATE INDEX IF NOT EXISTS idx_detections_org ON detections(org_id);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);
CREATE INDEX IF NOT EXISTS idx_events_run ON run_events(run_id);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def connect() -> sqlite3.Connection:
    ensure_directories()
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    ensure_directories()
    with db() as conn:
        conn.executescript(SCHEMA)
        _migrate(conn)


def _migrate(conn: sqlite3.Connection) -> None:
    """Tiny additive migrations keep existing local demo databases usable."""
    additions = {
        "model_evals": {
            "own_test_accuracy": "REAL",
            "own_test_f1": "REAL",
        },
    }
    for table, columns in additions.items():
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, sql_type in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")


def reset_db() -> None:
    """Drop all application data (used by the demo reset endpoint/script)."""
    if DB_PATH.exists():
        DB_PATH.unlink()
    for suffix in ("-wal", "-shm"):
        side = DB_PATH.with_name(DB_PATH.name + suffix)
        if side.exists():
            side.unlink()
    init_db()
