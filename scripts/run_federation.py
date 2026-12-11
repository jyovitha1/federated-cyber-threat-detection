"""Run a complete federated learning job from the command line.

    python scripts/run_federation.py --rounds 5 --epochs 3

This drives the same orchestrator as the dashboard: a real Flower gRPC server
subprocess plus one client subprocess per prepared organization.  It prints
round-by-round metrics and exits when the run completes.  Useful for CI,
repeatable experiments and the project report.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import repository  # noqa: E402
from app.database import init_db  # noqa: E402
from app.services import datasets as dataset_service  # noqa: E402
from app.services.training import manager  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a federated training job")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--baseline", action="store_true",
                        help="also train stand-alone local baselines first")
    args = parser.parse_args()

    init_db()
    dataset_service.bootstrap_data()
    dataset_service.ensure_all_ready()

    if args.baseline:
        print("Training local-only baselines ...", flush=True)
        run_id = manager.start_baseline(epochs=8)
        while manager.is_busy():
            time.sleep(1)
        print(f"  baseline run #{run_id}: {repository.get_run(run_id)['status']}", flush=True)

    run_id = manager.start_federated(
        rounds=args.rounds, local_epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.lr,
    )
    print(f"Federated run #{run_id} started", flush=True)

    last_event = 0
    while manager.is_busy():
        events = repository.list_events(run_id, limit=200)
        for event in events[last_event:]:
            print(f"  [{event['level']:<7}] {event['message']}", flush=True)
        last_event = len(events)
        time.sleep(1.5)

    run = repository.get_run(run_id)
    print(f"\nRun #{run_id} status: {run['status']} "
          f"({run['rounds_completed']}/{run['rounds_requested']} rounds)", flush=True)
    for row in repository.get_rounds(run_id):
        print(
            f"  round {row['round']}: global acc "
            f"{(row['global_accuracy'] or 0):.4f}  f1 {(row['global_f1'] or 0):.4f}  "
            f"({row['duration_ms'] or 0} ms)",
            flush=True,
        )
    audit = repository.get_evals(run_id, "global_audit")
    if audit:
        a = audit[-1]
        print(
            f"  audit holdout: acc {a['accuracy']:.4f}  precision {a['precision']:.4f}  "
            f"recall {a['recall']:.4f}  f1 {a['f1']:.4f}  roc-auc {(a['roc_auc'] or 0):.4f}",
            flush=True,
        )
    return 0 if run["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
