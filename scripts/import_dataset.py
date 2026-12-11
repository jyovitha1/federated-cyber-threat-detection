"""Attach a real CICIDS2017 / UNSW-NB15 CSV to one simulated organization.

    python scripts/import_dataset.py --org 1 --source cicids2017 --file "C:\\data\\Wednesday-workingHours.pcap_ISCX.csv"

The importer maps dataset-specific columns into the canonical 32-feature
schema, cleans infinities/duplicates, imputes missing values and builds the
local train/test tensors.  Raw rows stay under the organization's silo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import repository  # noqa: E402
from app.config import ensure_directories  # noqa: E402
from app.database import init_db  # noqa: E402
from app.services import datasets as dataset_service  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Import a real intrusion-detection CSV")
    parser.add_argument("--org", type=int, required=True, help="organization id")
    parser.add_argument("--source", choices=["cicids2017", "unsw-nb15"], required=True)
    parser.add_argument("--file", required=True, help="path to the raw CSV")
    parser.add_argument("--prepare", action="store_true", default=True,
                        help="run preprocessing immediately (default)")
    args = parser.parse_args()

    ensure_directories()
    init_db()
    org = repository.get_organization(args.org)
    if not org:
        print(f"Organization {args.org} does not exist", flush=True)
        return 2
    csv_path = Path(args.file)
    if not csv_path.exists() or csv_path.suffix.lower() != ".csv":
        print(f"CSV not found: {csv_path}", flush=True)
        return 3

    repository.set_org_data_source(args.org, args.source, str(csv_path))
    try:
        info = dataset_service.prepare_organization(
            repository.get_organization(args.org), force=True
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Import failed: {type(exc).__name__}: {exc}", flush=True)
        return 1
    if not info:
        print("Import produced no dataset", flush=True)
        return 1

    print(
        f"Imported {args.source} into {org['name']}: "
        f"{info['total_samples']:,} flows, {info['feature_count']} features, "
        f"train={info['train_samples']:,} test={info['test_samples']:,}",
        flush=True,
    )
    print(f"Class distribution: {info['class_distribution']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
