"""Launch one Flower client process (one organization / data silo)."""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flwr.client import start_client  # noqa: E402

from app import repository  # noqa: E402
from app.config import RUNS_DIR, ensure_directories  # noqa: E402
from app.database import init_db  # noqa: E402
from fl_core.client import ThreatClient  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FEDSHIELD Flower client")
    parser.add_argument("--org-id", type=int, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--server", default="127.0.0.1:9095")
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--max-wait-time", type=float, default=45.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories()
    init_db()
    org = repository.get_organization(args.org_id)
    if not org:
        print(f"Organization {args.org_id} not found", flush=True)
        return 2

    with repository.db() as conn:
        dataset = conn.execute("SELECT * FROM datasets WHERE org_id = ?", (args.org_id,)).fetchone()
    if not dataset:
        print(f"Organization {org['slug']} has no prepared dataset", flush=True)
        return 3

    run_dir = RUNS_DIR / f"run_{args.run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[{org['slug']}] connecting to {args.server} (run {args.run_id}); "
        f"local data stays on this silo",
        flush=True,
    )
    try:
        client = ThreatClient(
            org=org,
            train_path=Path(dataset["train_path"]),
            test_path=Path(dataset["test_path"]),
            run_dir=run_dir,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            lr=args.learning_rate,
            seed=1000 + args.org_id,
        )
        start_client(
            server_address=args.server,
            client=client.to_client(),
            max_retries=args.max_retries,
            max_wait_time=args.max_wait_time,
        )
        print(f"[{org['slug']}] finished federated run {args.run_id}", flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        (run_dir / f"org_{org['slug']}_error.txt").write_text(
            f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

