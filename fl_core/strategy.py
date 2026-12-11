"""
Flower FedAvg strategy with round-level tracking.

FedAvg's weighted aggregation is implemented by Flower itself.  This subclass
adds observability (per-organization metrics, round timings, event log) and
persists the aggregated global weights after every round.  It also runs a
centralized evaluation on a **disjoint audit holdout** -- never on any
organization's data.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from flwr.common import (
    FitRes,
    Parameters,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from app import repository
from .model import build_model, evaluate_model, get_parameters, save_model_bundle, set_parameters
from .schema import FEATURE_COLUMNS, CLASSES


def _weighted(values: List[Tuple[int, float]], weights: Optional[List[float]] = None) -> float:
    total = sum(n for n, _ in values)
    if total <= 0:
        return 0.0
    return float(sum(n * v for n, v in values) / total)


class TrackingFedAvg(FedAvg):
    """FedAvg + database metrics + global checkpointing."""

    def __init__(
        self,
        *,
        run_id: int,
        run_dir: Path,
        global_model_path: Path,
        global_meta_path: Path,
        num_rounds: int,
        local_epochs: int,
        batch_size: int,
        learning_rate: float,
        audit_x: np.ndarray,
        audit_y: np.ndarray,
        min_clients: int = 3,
    ) -> None:
        self.run_id = run_id
        self.run_dir = run_dir
        self.global_model_path = global_model_path
        self.global_meta_path = global_meta_path
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.audit_x = audit_x
        self.audit_y = audit_y
        self.round_started: Dict[int, float] = {}
        self.last_audit: Optional[dict] = None

        initial_model = build_model(seed=2026)
        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=min_clients,
            min_evaluate_clients=min_clients,
            min_available_clients=min_clients,
            accept_failures=False,
            initial_parameters=ndarrays_to_parameters(get_parameters(initial_model)),
            evaluate_fn=self._central_audit_evaluation,
            on_fit_config_fn=self._fit_config,
            on_evaluate_config_fn=self._evaluate_config,
            fit_metrics_aggregation_fn=self._aggregate_fit_metrics,
            evaluate_metrics_aggregation_fn=self._aggregate_evaluate_metrics,
            inplace=False,
        )

    # -- config sent to clients --------------------------------------------
    def _fit_config(self, server_round: int) -> dict:
        return {
            "round": int(server_round),
            "local_epochs": int(self.local_epochs),
            "batch_size": int(self.batch_size),
            "learning_rate": float(self.learning_rate),
        }

    def _evaluate_config(self, server_round: int) -> dict:
        return {"round": int(server_round)}

    # -- aggregation callbacks ---------------------------------------------
    def _aggregate_fit_metrics(self, metrics: List[Tuple[int, dict]]) -> dict:
        acc = _weighted([(n, float(m.get("local_accuracy", 0.0))) for n, m in metrics])
        f1 = _weighted([(n, float(m.get("local_f1", 0.0))) for n, m in metrics])
        return {"local_accuracy": acc, "local_f1": f1, "clients": float(len(metrics))}

    def _aggregate_evaluate_metrics(self, metrics: List[Tuple[int, dict]]) -> dict:
        keys = ("accuracy", "precision", "recall", "f1", "attack_recall")
        out = {
            key: _weighted([(n, float(m.get(key, 0.0))) for n, m in metrics])
            for key in keys
        }
        out["clients"] = float(len(metrics))
        return out

    # -- hooks --------------------------------------------------------------
    def configure_fit(self, server_round: int, parameters: Parameters, client_manager):
        self.round_started[server_round] = time.time()
        repository.add_event(
            self.run_id,
            f"Round {server_round}/{self.num_rounds}: global weights distributed to clients",
        )
        return super().configure_fit(server_round, parameters, client_manager)

    def configure_evaluate(self, server_round: int, parameters: Parameters, client_manager):
        repository.add_event(
            self.run_id,
            f"Round {server_round}/{self.num_rounds}: evaluating global model on each silo's local holdout",
        )
        return super().configure_evaluate(server_round, parameters, client_manager)

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures,
    ) -> Tuple[Optional[Parameters], dict]:
        org_metrics: Dict[int, dict] = {}
        for _proxy, fit_res in results:
            metrics = fit_res.metrics or {}
            org_id = int(metrics.get("org_id", 0) or 0)
            org_name = metrics.get("org_name", f"client-{org_id}")
            if not org_id:
                continue
            org_metrics[org_id] = metrics
            repository.add_event(
                self.run_id,
                f"{org_name}: local training complete — accuracy "
                f"{float(metrics.get('local_accuracy', 0)):.4f}, "
                f"F1 {float(metrics.get('local_f1', 0)):.4f} on "
                f"{int(metrics.get('train_samples', fit_res.num_examples)):,} flows",
                org_id=org_id,
            )

        aggregated = super().aggregate_fit(server_round, results, failures)
        if aggregated is None:
            repository.add_event(
                self.run_id,
                f"Round {server_round}: aggregation failed (missing client updates)",
                level="error",
            )
            return aggregated

        parameters_agg, _metrics = aggregated
        ndarrays = parameters_to_ndarrays(parameters_agg)
        model = build_model()
        set_parameters(model, ndarrays)
        self._persist_model(model, server_round, None)

        local_acc = _weighted(
            [(int(m.get("train_samples", 1)), float(m.get("local_accuracy", 0.0)))
             for m in org_metrics.values()]
        ) if org_metrics else 0.0
        duration_ms = int((time.time() - self.round_started.get(server_round, time.time())) * 1000)
        repository.upsert_round(
            self.run_id, server_round,
            {"local_accuracy": local_acc, "duration_ms": duration_ms},
        )
        for org_id, metrics in org_metrics.items():
            repository.upsert_org_round(
                self.run_id, server_round, org_id,
                {
                    "local_loss": float(metrics.get("local_loss", 0.0)),
                    "local_accuracy": float(metrics.get("local_accuracy", 0.0)),
                    "local_f1": float(metrics.get("local_f1", 0.0)),
                    "samples": int(metrics.get("train_samples", 0)),
                },
            )
        repository.add_event(
            self.run_id,
            f"Round {server_round}: FedAvg aggregated {len(results)} client updates "
            f"(weighted by local sample counts)",
        )
        repository.update_run(self.run_id, rounds_completed=server_round)
        return aggregated

    def aggregate_evaluate(self, server_round: int, results, failures):
        for _proxy, eval_res in results:
            metrics = eval_res.metrics or {}
            org_id = int(metrics.get("org_id", 0) or 0)
            if not org_id:
                continue
            repository.patch_org_round_global(
                self.run_id, server_round, org_id,
                {
                    "global_loss": float(eval_res.loss),
                    "global_accuracy": float(metrics.get("accuracy", 0.0)),
                    "global_f1": float(metrics.get("f1", 0.0)),
                    "samples": int(metrics.get("samples", eval_res.num_examples)),
                },
            )
        aggregated = super().aggregate_evaluate(server_round, results, failures)
        if aggregated is not None:
            loss, metrics = aggregated
            repository.add_event(
                self.run_id,
                f"Round {server_round}: global model evaluated on client holdouts — "
                f"accuracy {float(metrics.get('accuracy', 0)):.4f}, "
                f"macro F1 {float(metrics.get('f1', 0)):.4f}",
            )
        if failures:
            repository.add_event(
                self.run_id,
                f"Round {server_round}: {len(failures)} client evaluation failure(s)",
                level="warning",
            )
        return aggregated

    # -- centralized evaluation --------------------------------------------
    def _central_audit_evaluation(self, server_round: int, parameters: List[np.ndarray], config: dict):
        """Evaluate the global model on the server's disjoint audit holdout."""
        model = build_model()
        set_parameters(model, parameters)
        metrics = evaluate_model(model, self.audit_x, self.audit_y, compute_roc=True)
        self.last_audit = metrics
        self._persist_model(model, server_round, metrics)

        duration_ms = int((time.time() - self.round_started.get(server_round, time.time())) * 1000)
        repository.patch_round_global(
            self.run_id, server_round,
            {
                "global_loss": metrics["loss"],
                "global_accuracy": metrics["accuracy"],
                "global_precision": metrics["precision"],
                "global_recall": metrics["recall"],
                "global_f1": metrics["f1"],
                "duration_ms": duration_ms,
            },
        )
        if server_round >= self.num_rounds:
            repository.save_eval(
                self.run_id, "global_audit", metrics, org_id=None, replace=True
            )
        repository.add_event(
            self.run_id,
            f"Round {server_round}: server audit holdout — accuracy "
            f"{metrics['accuracy']:.4f}, F1 {metrics['f1']:.4f}, ROC-AUC "
            f"{(metrics['roc_auc'] or 0):.4f} ({metrics['samples']:,} unseen flows)",
        )
        return metrics["loss"], {
            "accuracy": float(metrics["accuracy"]),
            "f1": float(metrics["f1"]),
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "roc_auc": float(metrics["roc_auc"] or 0.0),
        }

    def _persist_model(self, model, server_round: int, metrics: Optional[dict]) -> None:
        meta = {
            "run_id": self.run_id,
            "round": int(server_round),
            "strategy": "FedAvg",
            "features": FEATURE_COLUMNS,
            "classes": CLASSES,
            "accuracy": (metrics or {}).get("accuracy"),
            "f1": (metrics or {}).get("f1"),
            "samples": (metrics or {}).get("samples"),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        run_model_path = self.run_dir / "global_model.pt"
        save_model_bundle(model, run_model_path, meta)
        shutil.copyfile(run_model_path, self.global_model_path)
        self.global_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
