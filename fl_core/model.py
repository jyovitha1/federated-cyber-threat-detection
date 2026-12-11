"""
PyTorch model, training loop and evaluation utilities.

The same code is used by local baseline training, Flower clients and server-side
audit evaluation, which keeps results directly comparable.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from .data import class_weights
from .schema import CLASSES, FEATURE_COLUMNS, NUM_CLASSES

DEFAULT_HIDDEN = (128, 64)
DEFAULT_DROPOUT = 0.15
MODEL_VERSION = "fedsentinel-mlp-v1"


class ThreatMLP(nn.Module):
    """Compact multi-layer perceptron for tabular network-flow classification."""

    def __init__(
        self,
        input_dim: int = len(FEATURE_COLUMNS),
        hidden_dims: Tuple[int, int] = DEFAULT_HIDDEN,
        num_classes: int = NUM_CLASSES,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.features = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.LayerNorm(h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
        )
        self.classifier = nn.Linear(h2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(seed: Optional[int] = None) -> ThreatMLP:
    if seed is not None:
        set_seed(seed)
    return ThreatMLP()


def get_parameters(model: nn.Module) -> List[np.ndarray]:
    return [val.detach().cpu().numpy().astype(np.float32) for val in model.state_dict().values()]


def set_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    keys = list(model.state_dict().keys())
    if len(keys) != len(parameters):
        raise ValueError(f"Expected {len(keys)} parameter tensors, received {len(parameters)}")
    state = {}
    for key, value in zip(keys, parameters):
        tensor = torch.as_tensor(np.asarray(value))
        expected = model.state_dict()[key]
        if tuple(tensor.shape) != tuple(expected.shape):
            raise ValueError(f"Shape mismatch for {key}: {tuple(tensor.shape)} vs {tuple(expected.shape)}")
        state[key] = tensor.to(dtype=expected.dtype)
    model.load_state_dict(state, strict=True)


def train_model(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 3,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    class_weight: Optional[np.ndarray] = None,
    seed: int = 42,
    verbose: bool = False,
) -> Dict[str, float]:
    """Train in place and return per-epoch loss/accuracy history."""
    set_seed(seed)
    model.train()
    X_t = torch.from_numpy(np.ascontiguousarray(X)).float()
    y_t = torch.from_numpy(np.ascontiguousarray(y)).long()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(X_t, y_t),
        batch_size=min(batch_size, max(8, len(y_t))),
        shuffle=True,
        generator=generator,
        drop_last=False,
    )
    if class_weight is None:
        weight = torch.tensor(class_weights(y), dtype=torch.float32)
    else:
        weight = torch.tensor(class_weight, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: List[dict] = []
    for epoch in range(epochs):
        total_loss, total_correct, total_seen = 0.0, 0, 0
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
            total_correct += int((logits.argmax(dim=1) == yb).sum().item())
            total_seen += len(yb)
        epoch_loss = total_loss / max(total_seen, 1)
        epoch_acc = total_correct / max(total_seen, 1)
        history.append({"epoch": epoch + 1, "loss": round(epoch_loss, 6), "accuracy": round(epoch_acc, 6)})
        if verbose:
            print(f"    epoch {epoch + 1}/{epochs} - loss {epoch_loss:.4f} - acc {epoch_acc:.4f}")
    model.eval()
    return {
        "epochs": float(epochs),
        "train_loss": history[-1]["loss"] if history else 0.0,
        "train_accuracy": history[-1]["accuracy"] if history else 0.0,
        "history": history,  # type: ignore[dict-item]
    }


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    outputs: List[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[start : start + batch_size])).float()
        logits = model(xb)
        outputs.append(torch.softmax(logits, dim=1).cpu().numpy())
    if not outputs:
        return np.zeros((0, NUM_CLASSES), dtype=np.float32)
    return np.vstack(outputs).astype(np.float32)


def evaluate_model(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    compute_roc: bool = True,
) -> Dict:
    """Compute accuracy / macro precision-recall-F1 / confusion / per-class report."""
    if len(y) == 0:
        return {"loss": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "samples": 0, "per_class": {}, "confusion": [], "roc_auc": None,
                "attack_precision": 0.0, "attack_recall": 0.0, "attack_f1": 0.0}
    proba = predict_proba(model, X)
    preds = proba.argmax(axis=1)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.ascontiguousarray(X)).float())
        loss = float(nn.functional.cross_entropy(logits, torch.from_numpy(y).long()).item())

    labels = list(range(NUM_CLASSES))
    report = classification_report(
        y, preds, labels=labels, target_names=CLASSES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y, preds, labels=labels)
    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in CLASSES
    }
    attack_true = (y != 0).astype(int)
    attack_pred = (preds != 0).astype(int)
    roc = None
    if compute_roc and len(np.unique(y)) > 1 and len(np.unique(y)) >= 2:
        try:
            roc = float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=labels))
        except ValueError:
            roc = None

    return {
        "loss": round(loss, 6),
        "accuracy": round(float(accuracy_score(y, preds)), 6),
        "precision": round(float(precision_score(y, preds, average="macro", zero_division=0)), 6),
        "recall": round(float(recall_score(y, preds, average="macro", zero_division=0)), 6),
        "f1": round(float(f1_score(y, preds, average="macro", zero_division=0)), 6),
        "samples": int(len(y)),
        "per_class": per_class,
        "confusion": cm.tolist(),
        "roc_auc": round(roc, 6) if roc is not None else None,
        "attack_precision": round(float(precision_score(attack_true, attack_pred, zero_division=0)), 6),
        "attack_recall": round(float(recall_score(attack_true, attack_pred, zero_division=0)), 6),
        "attack_f1": round(float(f1_score(attack_true, attack_pred, zero_division=0)), 6),
    }


def save_model_bundle(
    model: nn.Module,
    path: Path,
    metadata: Optional[dict] = None,
) -> None:
    """Persist weights plus everything needed to reload them safely."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": MODEL_VERSION,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "features": FEATURE_COLUMNS,
        "classes": CLASSES,
        "input_dim": getattr(model, "input_dim", len(FEATURE_COLUMNS)),
        "hidden_dims": list(DEFAULT_HIDDEN),
        "num_classes": getattr(model, "num_classes", NUM_CLASSES),
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_model_bundle(path: Path) -> Tuple[ThreatMLP, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = ThreatMLP(
        input_dim=payload.get("input_dim", len(FEATURE_COLUMNS)),
        hidden_dims=tuple(payload.get("hidden_dims", DEFAULT_HIDDEN)),
        num_classes=payload.get("num_classes", NUM_CLASSES),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


def metrics_to_json(metrics: Dict) -> str:
    return json.dumps(metrics, separators=(",", ":"), default=float)
