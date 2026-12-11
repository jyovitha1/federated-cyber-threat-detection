"""Train a standalone, local-only model for one organization (baseline).

This is the privacy-preserving baseline used for the "local vs federated"
comparison.  It runs inside the organization's own process and never sends raw
data anywhere; only its evaluation summary is written for the dashboard.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import repository  # noqa: E402
from app.config import AUDIT_DIR, LOCAL_MODELS_DIR, PROCESSED_DIR, RUNS_DIR, ensure_directories  # noqa: E402
from app.database import init_db  # noqa: E402
from fl_core.data import (  # noqa: E402
    FlowPreprocessor, class_weights, ensure_audit_set, ensure_reference_preprocessor,
    load_audit_arrays, load_split,
)
from fl_core.model import (  # noqa: E402
    build_model, evaluate_model, save_model_bundle, train_model,
)
from fl_core.schema import NUM_CLASSES  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local-only baseline training")
    parser.add_argument("--org-id", type=int, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories()
    init_db()
    org = repository.get_organization(args.org_id)
    with repository.db() as conn:
        dataset = conn.execute("SELECT * FROM datasets WHERE org_id = ?", (args.org_id,)).fetchone()
    if not org or not dataset:
        print(f"Organization {args.org_id} is not prepared", flush=True)
        return 2

    run_dir = RUNS_DIR / f"run_{args.run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    X_train, y_train = load_split(Path(dataset["train_path"]))
    X_test, y_test = load_split(Path(dataset["test_path"]))
    model = build_model(seed=5000 + args.org_id)
    print(f"[{org['slug']}] local-only training on {len(y_train):,} flows for {args.epochs} epochs",
          flush=True)
    history = train_model(
        model, X_train, y_train, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.learning_rate, class_weight=class_weights(y_train, NUM_CLASSES),
        seed=7000 + args.org_id, verbose=True,
    )
    own_test = evaluate_model(model, X_test, y_test, compute_roc=True)

    # Same public, disjoint benchmark is available to every participant for
    # evaluation only; this makes local vs global comparison apples-to-apples.
    audit_csv = ensure_audit_set(AUDIT_DIR)
    shared_pre = ensure_reference_preprocessor(PROCESSED_DIR)
    audit_x, audit_y = load_audit_arrays(audit_csv, shared_pre)
    audit_metrics = evaluate_model(model, audit_x, audit_y, compute_roc=True)

    payload = {
        "org_id": int(org["id"]),
        "org_name": org["name"],
        "slug": org["slug"],
        "rounds": int(args.epochs),
        "train_seconds": round(time.time() - started, 2),
        "train_loss": history["train_loss"],
        "train_accuracy": history["train_accuracy"],
        "audit": audit_metrics,
        "own_test": own_test,
    }
    out = run_dir / f"org_{org['slug']}_baseline.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_model_bundle(
        model, LOCAL_MODELS_DIR / f"{org['slug']}.pt",
        {"run_id": args.run_id, "org_id": org["id"], "epochs": args.epochs,
         "audit_accuracy": audit_metrics["accuracy"]},
    )
    print(
        f"[{org['slug']}] baseline complete: audit acc {audit_metrics['accuracy']:.4f}, "
        f"own holdout acc {own_test['accuracy']:.4f} ({time.time() - started:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

