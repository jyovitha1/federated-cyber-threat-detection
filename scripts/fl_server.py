"""Launch the Flower gRPC server (FedAvg) for one federated training run.

Run directly:
    python scripts/fl_server.py --run-id 1 --rounds 5
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flwr.server import ServerConfig, start_server  # noqa: E402

from app import repository  # noqa: E402
from app.config import (  # noqa: E402
    AUDIT_DIR, GLOBAL_MODEL_META, GLOBAL_MODEL_PATH, MODELS_DIR, PROCESSED_DIR, RUNS_DIR,
    ensure_directories,
)
from app.database import init_db, utc_now  # noqa: E402
from fl_core.data import (  # noqa: E402
    ensure_audit_set, ensure_reference_preprocessor, load_audit_arrays,
)
from fl_core.strategy import TrackingFedAvg  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FEDSHIELD Flower server")
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9095)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--min-clients", type=int, default=3)
    parser.add_argument("--round-timeout", type=int, default=240)
    parser.add_argument("--audit-csv", type=str, default="")
    parser.add_argument("--audit-preprocessor", type=str, default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories()
    init_db()
    run = repository.get_run(args.run_id)
    if not run:
        print(f"Run {args.run_id} does not exist", flush=True)
        return 2

    run_dir = RUNS_DIR / f"run_{args.run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    repository.update_run(args.run_id, status="running", started_at=utc_now(),
                          server_address=f"{args.host}:{args.port}")
    repository.add_event(
        args.run_id,
        f"Flower gRPC server started on {args.host}:{args.port} "
        f"({args.rounds} FedAvg rounds, {args.local_epochs} local epochs)",
    )
    print(f"[server] Flower server for run {args.run_id} on {args.host}:{args.port}", flush=True)

    try:
        audit_csv = Path(args.audit_csv) if args.audit_csv else ensure_audit_set(AUDIT_DIR)
        pre_path = (
            Path(args.audit_preprocessor) if args.audit_preprocessor
            else ensure_reference_preprocessor(PROCESSED_DIR)
        )
        audit_x, audit_y = load_audit_arrays(audit_csv, pre_path)
        print(f"[server] audit holdout loaded: {audit_x.shape} from {audit_csv}", flush=True)
        repository.add_event(
            args.run_id,
            f"Server audit benchmark ready: {len(audit_y):,} disjoint flows "
            f"(never used for training)",
        )

        strategy = TrackingFedAvg(
            run_id=args.run_id,
            run_dir=run_dir,
            global_model_path=GLOBAL_MODEL_PATH,
            global_meta_path=GLOBAL_MODEL_META,
            num_rounds=args.rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            audit_x=audit_x,
            audit_y=audit_y,
            min_clients=args.min_clients,
        )

        history = start_server(
            server_address=f"{args.host}:{args.port}",
            config=ServerConfig(num_rounds=args.rounds, round_timeout=args.round_timeout),
            strategy=strategy,
        )

        history_payload = {
            "losses_distributed": [(r, float(v)) for r, v in history.losses_distributed],
            "metrics_distributed": {
                k: [(r, float(v)) for r, v in vals] for k, vals in history.metrics_distributed.items()
            },
            "losses_centralized": [(r, float(v)) for r, v in history.losses_centralized],
            "metrics_centralized": {
                k: [(r, float(v)) for r, v in vals] for k, vals in history.metrics_centralized.items()
            },
        }
        (run_dir / "history.json").write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

        rounds_done = max(
            [r for r, _ in history.losses_centralized] or
            [r for r, _ in history.losses_distributed] or [args.rounds]
        )
        repository.update_run(
            args.run_id,
            status="completed",
            rounds_completed=rounds_done,
            finished_at=utc_now(),
            error=None,
        )
        repository.add_event(
            args.run_id,
            f"Federated training completed: {rounds_done} rounds. "
            f"Global checkpoint written to storage/models/global_model.pt",
        )
        print(f"[server] completed {rounds_done} rounds", flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        repository.update_run(
            args.run_id,
            status="failed",
            finished_at=utc_now(),
            error=f"{type(exc).__name__}: {exc}",
        )
        repository.add_event(args.run_id, f"Flower server failed: {exc}", level="error")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

