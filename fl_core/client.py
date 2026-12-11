"""
Flower client representing one participating organization.

The client loads only its own local train/test tensors, trains locally, and
returns model **parameters plus metrics** to the server.  Raw records never
leave the process: the only objects crossing the network boundary are numpy
weights (serialized by Flower) and scalar evaluation metrics.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from flwr.client import NumPyClient

from .data import class_weights, load_split
from .model import (
    build_model,
    evaluate_model,
    get_parameters,
    set_parameters,
    train_model,
)
from .schema import NUM_CLASSES


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


class ThreatClient(NumPyClient):
    """Local training + evaluation for a single simulated organization."""

    def __init__(
        self,
        org: dict,
        train_path: Path,
        test_path: Path,
        run_dir: Path,
        local_epochs: int = 3,
        batch_size: int = 128,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.org = org
        self.run_dir = run_dir
        self.local_epochs = int(local_epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.seed = int(seed)
        self.X_train, self.y_train = load_split(train_path)
        self.X_test, self.y_test = load_split(test_path)
        self.model = build_model(seed=self.seed)

    # -- Flower API ---------------------------------------------------------
    def get_parameters(self, config: Dict | None = None) -> List[np.ndarray]:
        return get_parameters(self.model)

    def fit(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[List[np.ndarray], int, Dict]:
        round_no = int(config.get("round", 0))
        epochs = int(config.get("local_epochs", self.local_epochs))
        batch_size = int(config.get("batch_size", self.batch_size))
        lr = float(config.get("learning_rate", self.lr))
        started = time.time()

        print(
            f"[{self.org['slug']}] round {round_no}: received global weights "
            f"({len(parameters)} tensors); training {epochs} epoch(s) on "
            f"{len(self.y_train):,} local flows",
            flush=True,
        )
        set_parameters(self.model, parameters)
        history = train_model(
            self.model,
            self.X_train,
            self.y_train,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            class_weight=class_weights(self.y_train, NUM_CLASSES),
            seed=self.seed + round_no,
            verbose=False,
        )
        local_metrics = evaluate_model(self.model, self.X_test, self.y_test, compute_roc=False)
        local_metrics.update({
            "round": round_no,
            "org_id": int(self.org["id"]),
            "org_name": self.org["name"],
            "model_type": "local",
            "train_samples": int(len(self.y_train)),
            "test_samples": int(len(self.y_test)),
            "train_seconds": round(time.time() - started, 3),
            "epochs": history["history"],
        })
        _atomic_json(self.run_dir / f"org_{self.org['slug']}_local_eval.json", local_metrics)
        print(
            f"[{self.org['slug']}] local model round {round_no}: "
            f"acc={local_metrics['accuracy']:.4f} f1={local_metrics['f1']:.4f} "
            f"loss={history['train_loss']:.4f} ({time.time() - started:.1f}s)",
            flush=True,
        )
        return (
            get_parameters(self.model),
            len(self.y_train),
            {
                "org_id": int(self.org["id"]),
                "org_name": str(self.org["name"]),
                "local_accuracy": float(local_metrics["accuracy"]),
                "local_f1": float(local_metrics["f1"]),
                "local_loss": float(local_metrics["loss"]),
                "train_loss": float(history["train_loss"]),
                "train_samples": int(len(self.y_train)),
                "round": round_no,
            },
        )

    def evaluate(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[float, int, Dict]:
        round_no = int(config.get("round", 0))
        set_parameters(self.model, parameters)
        metrics = evaluate_model(self.model, self.X_test, self.y_test, compute_roc=False)
        metrics.update({
            "round": round_no,
            "org_id": int(self.org["id"]),
            "org_name": self.org["name"],
            "model_type": "global",
            "test_samples": int(len(self.y_test)),
        })
        _atomic_json(self.run_dir / f"org_{self.org['slug']}_global_eval.json", metrics)
        print(
            f"[{self.org['slug']}] global model round {round_no}: "
            f"acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f}",
            flush=True,
        )
        return (
            float(metrics["loss"]),
            len(self.y_test),
            {
                "org_id": int(self.org["id"]),
                "org_name": str(self.org["name"]),
                "accuracy": float(metrics["accuracy"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1": float(metrics["f1"]),
                "attack_recall": float(metrics["attack_recall"]),
                "samples": int(len(self.y_test)),
                "round": round_no,
            },
        )
