"""Dataset preparation orchestration: generating/importing and caching org data."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd

from app import repository
from app.config import (
    AUDIT_DIR, PROCESSED_DIR, RAW_DIR, SYNTHETIC_DIR, ensure_directories,
)
from app.database import init_db
from fl_core.data import (
    DEFAULT_PRIORS,
    ORG_CATALOG,
    FlowPreprocessor,
    PreparedDataset,
    ensure_audit_set,
    ensure_reference_preprocessor,
    generate_synthetic_dataset,
    load_raw_dataset,
    prepare_dataset,
    dataset_summary,
)
from fl_core.schema import CLASSES


def _catalog_entry(slug: str) -> Optional[dict]:
    return next((o for o in ORG_CATALOG if o["slug"] == slug), None)


def _dataset_row(org_id: int) -> Optional[dict]:
    with repository.db() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE org_id = ?", (org_id,)).fetchone()
    return dict(row) if row else None


def _paths_exist(row: Optional[dict]) -> bool:
    if not row:
        return False
    required = ["train_path", "test_path", "meta_path", "preprocessor_path"]
    return all(row.get(key) and Path(row[key]).exists() for key in required)


def _source_label(source: str) -> str:
    return {
        "synthetic": "Synthetic CICIDS-style flows",
        "cicids2017": "CICIDS2017 (mapped)",
        "unsw-nb15": "UNSW-NB15 (mapped)",
    }.get(source, source)


def prepare_organization(org: dict, force: bool = False) -> Optional[dict]:
    """Generate/import and preprocess one organization's data if necessary.

    Raw data is written under ``data/raw`` and remains owned by the simulated
    organization; only derived tensors are used by its local training process.
    """
    existing = _dataset_row(org["id"])
    if not force and _paths_exist(existing) and org.get("status") == "ready":
        return existing

    source = org.get("data_source") or "synthetic"
    raw_path: Optional[Path] = Path(org["data_path"]) if org.get("data_path") else None
    catalog = _catalog_entry(org["slug"])

    if source == "synthetic":
        raw_path = SYNTHETIC_DIR / f"{org['slug']}.csv"
        if force or not raw_path.exists():
            samples = (catalog or {}).get("samples", 5200)
            seed = (catalog or {}).get("seed", 7000 + org["id"])
            priors = (catalog or {}).get("priors", DEFAULT_PRIORS)
            df = generate_synthetic_dataset(
                org["slug"], samples, seed, priors, org_index=org["id"] - 1
            )
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(raw_path, index=False)
    else:
        if not raw_path or not raw_path.exists():
            repository.update_org_status(org["id"], "error")
            repository.add_event(
                None,
                f"Raw dataset not found for {org['name']}: {raw_path or 'no path configured'}",
                level="error", org_id=org["id"],
            )
            return None

    repository.update_org_status(org["id"], "preparing")
    started = time.time()
    try:
        raw_df = load_raw_dataset(raw_path, dataset=source)
        if source == "synthetic":
            shared_path = ensure_reference_preprocessor(PROCESSED_DIR)
        else:
            shared_path = PROCESSED_DIR / f"shared_{source}_preprocessor.joblib"
            if not shared_path.exists():
                sample = raw_df.sample(min(6000, len(raw_df)), random_state=7)
                FlowPreprocessor().fit(sample).save(shared_path)
        shared_pre = FlowPreprocessor.load(shared_path)
        prepared: PreparedDataset = prepare_dataset(
            raw_df, org["slug"], PROCESSED_DIR, seed=42 + int(org["id"]),
            preprocessor=shared_pre,
        )
    except Exception as exc:  # surfaced in the UI as a failed preparation
        repository.update_org_status(org["id"], "error")
        repository.add_event(None, f"Dataset preparation failed for {org['name']}: {exc}",
                             level="error", org_id=org["id"])
        raise

    total = prepared.train_samples + prepared.test_samples
    info = prepared.as_dict()
    info.update({
        "data_path": str(raw_path),
        "dataset_name": _source_label(source),
        "source_type": source,
        "total_samples": total,
        "class_count": sum(1 for v in prepared.class_distribution.values() if v > 0),
    })
    repository.upsert_dataset(org["id"], info)
    repository.set_org_data_source(org["id"], source, str(raw_path))
    repository.update_org_status(org["id"], "ready")
    repository.add_event(
        None,
        f"Prepared {total:,} {_source_label(source)} rows for {org['name']} "
        f"({prepared.train_samples:,} train / {prepared.test_samples:,} test, "
        f"{prepared.feature_count} features) in {time.time() - started:.1f}s",
        org_id=org["id"],
    )
    return _dataset_row(org["id"])


def bootstrap_data(force: bool = False) -> List[dict]:
    """Idempotent first-run bootstrap: seed orgs, build datasets + audit set."""
    ensure_directories()
    init_db()
    repository.seed_organizations(ORG_CATALOG)
    audit_path = ensure_audit_set(AUDIT_DIR)
    datasets = []
    for org in repository.list_organizations():
        try:
            info = prepare_organization(org, force=force)
            if info:
                datasets.append(info)
        except Exception:
            continue
    if not audit_path.exists():
        raise RuntimeError("Could not create the audit holdout dataset")
    return datasets


def regenerate(org_id: int) -> Optional[dict]:
    org = repository.get_organization(org_id)
    if not org:
        return None
    return prepare_organization(org, force=True)


def ensure_all_ready() -> None:
    ready = [o for o in repository.list_organizations() if o.get("status") == "ready"]
    if len(ready) < 2:
        raise RuntimeError(
            "At least two prepared organizations are required. "
            "Open the Organizations page and prepare datasets first."
        )


def class_distribution_for_chart(org: dict) -> List[dict]:
    dist = org.get("class_distribution") or {}
    return [
        {"label": cls, "count": int(dist.get(cls, 0))}
        for cls in CLASSES if int(dist.get(cls, 0)) > 0
    ]


def raw_dataset_summary(org_id: int) -> dict:
    org = repository.get_organization(org_id)
    if not org or not org.get("data_path"):
        return {}
    path = Path(org["data_path"])
    if not path.exists() or path.suffix != ".csv":
        return {}
    try:
        df = pd.read_csv(path, nrows=5000, low_memory=False)
        return dataset_summary(df)
    except Exception:
        return {}
