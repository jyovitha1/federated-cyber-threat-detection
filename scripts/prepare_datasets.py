"""Prepare all organization datasets and the shared audit holdout.

    python scripts/prepare_datasets.py
    python scripts/prepare_datasets.py --force     # regenerate synthetic silos
    python scripts/prepare_datasets.py --reset     # wipe DB + storage, start clean

Datasets are cached: re-running this script is cheap and never touches a
prepared silo unless ``--force``/``--reset`` is supplied.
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
from app.database import init_db, reset_db  # noqa: E402
from app.services import datasets as dataset_service  # noqa: E402
from fl_core.data import ORG_CATALOG  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare FEDSHIELD datasets")
    parser.add_argument("--force", action="store_true", help="regenerate every dataset")
    parser.add_argument("--reset", action="store_true", help="drop the database first")
    args = parser.parse_args()

    ensure_directories()
    if args.reset:
        reset_db()
    else:
        init_db()
    repository.seed_organizations(ORG_CATALOG)

    print("Preparing organization silos + shared audit holdout ...", flush=True)
    dataset_service.bootstrap_data(force=args.force)

    for org in repository.list_organizations():
        dist = org.get("class_distribution") or {}
        attack = sum(v for k, v in dist.items() if k != "Normal")
        print(
            f"  [{org['status']:>12}] {org['name']:<26} "
            f"{org.get('samples') or 0:>6,} flows  "
            f"({attack:,} attacks)  "
            f"{(org.get('dataset_name') or 'n/a')}",
            flush=True,
        )
    print("Done. Start the dashboard with: python run.py", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
