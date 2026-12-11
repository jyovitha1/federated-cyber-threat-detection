"""Threat detection inference with the latest federated global model."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import numpy as np
import pandas as pd

from app import repository
from app.config import GLOBAL_MODEL_PATH, MAX_DETECTION_HISTORY
from fl_core.data import FlowPreprocessor, load_split
from fl_core.model import load_model_bundle, predict_proba
from fl_core.schema import CLASSES, SEVERITY_ORDER, severity_for, threat_score


class DetectionError(RuntimeError):
    pass


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _max_severity(severities: List[str]) -> str:
    present = [s for s in SEVERITY_ORDER if s in severities]
    return present[0] if present else "Info"


def run_detection(sample_size: int = 150, org_id: Optional[int] = None) -> dict:
    """Replay local holdout flows through the global model and raise alerts.

    Inference runs inside the organization's boundary (the backend reads that
    org's preprocessor and test tensors), analogous to a SOC agent deployed at
    the silo.  The global model contains no raw traffic.
    """
    fed_run = repository.latest_completed_run("federated")
    if not fed_run:
        raise DetectionError("No completed federated run found. Train the global model first.")
    if not GLOBAL_MODEL_PATH.exists():
        raise DetectionError("Global model checkpoint is missing. Re-run federated training.")

    model, model_meta = load_model_bundle(GLOBAL_MODEL_PATH)
    batch_id = uuid.uuid4().hex[:10]
    now = datetime.now(timezone.utc)
    rng = np.random.default_rng(abs(hash(batch_id)) % (2**32))

    orgs = repository.list_organizations()
    if org_id:
        orgs = [o for o in orgs if o["id"] == org_id]
    if not orgs:
        raise DetectionError("No eligible organization found.")

    all_records: List[dict] = []
    org_summaries: List[dict] = []
    alerts: List[dict] = []

    with repository.db() as conn:
        datasets = {
            row["org_id"]: dict(row)
            for row in conn.execute("SELECT * FROM datasets").fetchall()
        }

    for org in orgs:
        ds = datasets.get(org["id"])
        if not ds or not ds.get("test_path") or not ds.get("meta_path"):
            continue
        try:
            X, y = load_split(ds["test_path"])
            meta = pd.read_csv(ds["meta_path"], low_memory=False)
        except Exception:
            continue
        if len(y) == 0:
            continue
        n = min(int(sample_size), len(y))
        idx = rng.choice(len(y), size=n, replace=False)
        probability = predict_proba(model, X[idx])
        confidence = probability.max(axis=1)
        predicted = probability.argmax(axis=1)

        org_records = []
        for pos, i in enumerate(idx):
            label = CLASSES[int(predicted[pos])]
            conf = float(confidence[pos])
            row = meta.iloc[int(i)]
            detected_at = now - timedelta(minutes=int(rng.integers(1, 480)))
            record = {
                "org_id": org["id"],
                "flow_id": str(row.get("flow_id", f"{i:016x}")),
                "src_ip": str(row.get("source_ip", "0.0.0.0")),
                "dst_ip": str(row.get("destination_ip", "0.0.0.0")),
                "protocol": str(row.get("protocol", "TCP")),
                "predicted_class": label,
                "actual_label": str(row.get("Label", "")),
                "confidence": round(conf, 4),
                "severity": severity_for(label, conf),
                "is_attack": int(label != "Normal"),
                "threat_score": threat_score(label, conf),
                "detected_at": _iso(detected_at),
            }
            org_records.append(record)

        all_records.extend(org_records)
        attacks = [r for r in org_records if r["is_attack"]]
        org_summary = {
            "org_id": org["id"],
            "org_name": org["name"],
            "org_color": org["color"],
            "analyzed": len(org_records),
            "attacks": len(attacks),
            "max_severity": _max_severity([r["severity"] for r in attacks]),
        }
        org_summaries.append(org_summary)

        if attacks:
            categories = pd.Series([r["predicted_class"] for r in attacks]).value_counts()
            top_category = str(categories.index[0])
            avg_conf = float(np.mean([r["confidence"] for r in attacks]))
            severity = _max_severity([r["severity"] for r in attacks])
            top_source = pd.Series([r["src_ip"] for r in attacks]).value_counts().index[0]
            alerts.append({
                "org_id": org["id"],
                "batch_id": batch_id,
                "severity": severity,
                "category": top_category,
                "title": f"{len(attacks)} malicious flows detected at {org['name']}",
                "message": (
                    f"{len(attacks)} of {len(org_records)} analysed flows were classified as "
                    f"attacks. Dominant category: {top_category} "
                    f"(mean confidence {avg_conf:.2f}). Highest-risk source: {top_source}. "
                    f"Global model: federated run #{fed_run['id']}."
                ),
                "created_at": _iso(now),
            })

            critical = sorted(
                [r for r in attacks if r["severity"] == "Critical"],
                key=lambda r: r["threat_score"], reverse=True,
            )[:2]
            for record in critical:
                alerts.append({
                    "org_id": org["id"],
                    "batch_id": batch_id,
                    "severity": "Critical",
                    "category": record["predicted_class"],
                    "title": f"Critical {record['predicted_class']} flow from {record['src_ip']}",
                    "message": (
                        f"Threat score {record['threat_score']}/100 on "
                        f"{record['protocol']} flow {record['flow_id']} targeting "
                        f"{record['dst_ip']}. Model confidence {record['confidence']:.3f}."
                    ),
                    "created_at": _iso(now),
                })

    if not all_records:
        raise DetectionError("No prepared local holdout data was available for detection.")

    repository.insert_detections(batch_id, fed_run["id"], all_records)
    repository.add_alerts(alerts)
    _trim_history()

    by_class = (
        pd.Series([r["predicted_class"] for r in all_records]).value_counts().to_dict()
    )
    by_severity = (
        pd.Series([r["severity"] for r in all_records]).value_counts().to_dict()
    )
    return {
        "batch_id": batch_id,
        "run_id": fed_run["id"],
        "model_round": model_meta.get("metadata", {}).get("round") or model_meta.get("round"),
        "analyzed": len(all_records),
        "attacks": sum(r["is_attack"] for r in all_records),
        "normal": sum(1 for r in all_records if not r["is_attack"]),
        "alerts_created": len(alerts),
        "by_class": [{"label": k, "count": int(v)} for k, v in by_class.items()],
        "by_severity": [{"label": k, "count": int(v)} for k, v in by_severity.items()],
        "orgs": org_summaries,
    }


def _trim_history() -> None:
    with repository.db() as conn:
        conn.execute(
            """DELETE FROM detections WHERE id NOT IN
               (SELECT id FROM detections ORDER BY id DESC LIMIT ?)""",
            (MAX_DETECTION_HISTORY,),
        )
