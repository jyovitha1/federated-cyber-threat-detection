"""All SQL queries used by the backend, kept in one place for clarity."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional

from .database import db, utc_now


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _rows(rows: Iterable[Any]) -> List[dict]:
    return [dict(r) for r in rows]


def _loads(value: Optional[str], default: Any = None) -> Any:
    if not value:
        return default if default is not None else {}
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default if default is not None else {}


def _dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), default=float)


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "organization"


# ---------------------------------------------------------------------------
# organizations + datasets
# ---------------------------------------------------------------------------

_ORG_SELECT = """
SELECT o.*, d.dataset_name, d.source_type, d.total_samples, d.train_samples,
       d.test_samples, d.feature_count, d.class_count, d.class_distribution,
       d.prepared_at,
       (SELECT e.accuracy FROM model_evals e WHERE e.org_id = o.id AND e.model_type = 'global'
         ORDER BY e.id DESC LIMIT 1) AS global_accuracy,
       (SELECT e.f1 FROM model_evals e WHERE e.org_id = o.id AND e.model_type = 'global'
         ORDER BY e.id DESC LIMIT 1) AS global_f1,
       (SELECT e.accuracy FROM model_evals e WHERE e.org_id = o.id AND e.model_type = 'local'
         ORDER BY e.id DESC LIMIT 1) AS local_accuracy
FROM organizations o
LEFT JOIN datasets d ON d.org_id = o.id
"""


def _org_row(row: Any) -> dict:
    org = dict(row)
    org["class_distribution"] = _loads(org.get("class_distribution"), {})
    org["samples"] = org.get("total_samples") or 0
    org["attack_samples"] = sum(
        count for label, count in org["class_distribution"].items() if label != "Normal"
    )
    org["feature_count"] = org.get("feature_count") or 0
    return org


def seed_organizations(catalog: List[dict]) -> None:
    with db() as conn:
        for org in catalog:
            exists = conn.execute(
                "SELECT id FROM organizations WHERE slug = ?", (org["slug"],)
            ).fetchone()
            if exists:
                continue
            conn.execute(
                """INSERT INTO organizations
                   (slug, name, sector, description, color, data_source, status, created_at)
                   VALUES (?, ?, ?, ?, ?, 'synthetic', 'not_prepared', ?)""",
                (org["slug"], org["name"], org["sector"], org["description"],
                 org["color"], utc_now()),
            )


def list_organizations() -> List[dict]:
    with db() as conn:
        rows = conn.execute(_ORG_SELECT + " ORDER BY o.id").fetchall()
    return [_org_row(r) for r in rows]


def get_organization(identifier: Any) -> Optional[dict]:
    sql = _ORG_SELECT + (" WHERE o.id = ?" if str(identifier).isdigit() else " WHERE o.slug = ?")
    with db() as conn:
        row = conn.execute(sql, (int(identifier) if str(identifier).isdigit() else identifier,)).fetchone()
    return _org_row(row) if row else None


def create_organization(name: str, sector: str, description: str, color: str = "#38bdf8") -> dict:
    base = slugify(name)
    with db() as conn:
        slug = base
        i = 2
        while conn.execute("SELECT 1 FROM organizations WHERE slug = ?", (slug,)).fetchone():
            slug = f"{base}-{i}"
            i += 1
        cur = conn.execute(
            """INSERT INTO organizations
               (slug, name, sector, description, color, data_source, status, created_at)
               VALUES (?, ?, ?, ?, ?, 'synthetic', 'not_prepared', ?)""",
            (slug, name.strip(), sector.strip(), description.strip(), color, utc_now()),
        )
        org_id = cur.lastrowid
    return get_organization(org_id)  # type: ignore[return-value]


def delete_organization(org_id: int) -> None:
    with db() as conn:
        conn.execute("DELETE FROM organizations WHERE id = ?", (org_id,))


def update_org_status(org_id: int, status: str) -> None:
    with db() as conn:
        conn.execute("UPDATE organizations SET status = ? WHERE id = ?", (status, org_id))


def upsert_dataset(org_id: int, info: dict) -> None:
    with db() as conn:
        conn.execute("UPDATE organizations SET status = 'ready', data_path = ? WHERE id = ?",
                     (info.get("data_path"), org_id))
        conn.execute(
            """INSERT INTO datasets
               (org_id, dataset_name, source_type, total_samples, train_samples, test_samples,
                feature_count, class_count, class_distribution, train_path, test_path,
                meta_path, preprocessor_path, prepared_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(org_id) DO UPDATE SET
                 dataset_name=excluded.dataset_name, source_type=excluded.source_type,
                 total_samples=excluded.total_samples, train_samples=excluded.train_samples,
                 test_samples=excluded.test_samples, feature_count=excluded.feature_count,
                 class_count=excluded.class_count, class_distribution=excluded.class_distribution,
                 train_path=excluded.train_path, test_path=excluded.test_path,
                 meta_path=excluded.meta_path, preprocessor_path=excluded.preprocessor_path,
                 prepared_at=excluded.prepared_at""",
            (
                org_id, info.get("dataset_name", "Synthetic flow dataset"),
                info.get("source_type", "synthetic"),
                info.get("total_samples", 0), info.get("train_samples", 0),
                info.get("test_samples", 0), info.get("feature_count", 0),
                info.get("class_count", 0), _dumps(info.get("class_distribution", {})),
                info.get("train_path"), info.get("test_path"), info.get("meta_path"),
                info.get("preprocessor_path"), utc_now(),
            ),
        )


def set_org_data_source(org_id: int, source: str, data_path: str) -> None:
    with db() as conn:
        conn.execute(
            "UPDATE organizations SET data_source = ?, data_path = ?, status = 'not_prepared' WHERE id = ?",
            (source, data_path, org_id),
        )


# ---------------------------------------------------------------------------
# training runs, rounds, events
# ---------------------------------------------------------------------------

def create_run(
    kind: str,
    rounds_requested: int = 0,
    local_epochs: int = 3,
    batch_size: int = 128,
    learning_rate: float = 0.001,
    config: Optional[dict] = None,
    mode: str = "simulated-grpc",
    server_address: str = "",
) -> int:
    with db() as conn:
        cur = conn.execute(
            """INSERT INTO training_runs
               (kind, status, rounds_requested, local_epochs, batch_size, learning_rate,
                strategy, mode, server_address, config, created_at)
               VALUES (?, 'queued', ?, ?, ?, ?, 'FedAvg', ?, ?, ?, ?)""",
            (kind, rounds_requested, local_epochs, batch_size, learning_rate, mode,
             server_address, _dumps(config or {}), utc_now()),
        )
        return int(cur.lastrowid)


def update_run(run_id: int, **fields: Any) -> None:
    if not fields:
        return
    allowed = {
        "status", "rounds_completed", "error", "started_at", "finished_at",
        "local_epochs", "batch_size", "learning_rate", "rounds_requested", "config",
        "server_address",
    }
    sets, values = [], []
    for key, value in fields.items():
        if key not in allowed:
            continue
        if key == "config":
            value = _dumps(value)
        sets.append(f"{key} = ?")
        values.append(value)
    if not sets:
        return
    values.append(run_id)
    with db() as conn:
        conn.execute(f"UPDATE training_runs SET {', '.join(sets)} WHERE id = ?", values)


def get_run(run_id: int) -> Optional[dict]:
    with db() as conn:
        row = conn.execute("SELECT * FROM training_runs WHERE id = ?", (run_id,)).fetchone()
    if not row:
        return None
    run = dict(row)
    run["config"] = _loads(run.get("config"), {})
    return run


def list_runs(limit: int = 20, kind: Optional[str] = None) -> List[dict]:
    sql = """SELECT r.*, (SELECT COUNT(*) FROM org_rounds o WHERE o.run_id = r.id) AS client_rounds
             FROM training_runs r"""
    params: List[Any] = []
    if kind:
        sql += " WHERE r.kind = ?"
        params.append(kind)
    sql += " ORDER BY r.id DESC LIMIT ?"
    params.append(limit)
    with db() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_run_row(r) for r in rows]


def _run_row(row: Any) -> dict:
    run = dict(row)
    run["config"] = _loads(run.get("config"), {})
    return run


def get_active_run() -> Optional[dict]:
    with db() as conn:
        row = conn.execute(
            """SELECT * FROM training_runs
               WHERE status IN ('queued', 'starting', 'running')
               ORDER BY id DESC LIMIT 1"""
        ).fetchone()
    return _run_row(row) if row else None


def latest_completed_run(kind: str) -> Optional[dict]:
    with db() as conn:
        row = conn.execute(
            """SELECT * FROM training_runs WHERE kind = ? AND status = 'completed'
               ORDER BY id DESC LIMIT 1""",
            (kind,),
        ).fetchone()
    return _run_row(row) if row else None


def add_event(run_id: Optional[int], message: str, level: str = "info", org_id: Optional[int] = None) -> None:
    with db() as conn:
        conn.execute(
            "INSERT INTO run_events (run_id, org_id, level, message, created_at) VALUES (?, ?, ?, ?, ?)",
            (run_id, org_id, level, message, utc_now()),
        )


def list_events(run_id: int, limit: int = 300) -> List[dict]:
    with db() as conn:
        rows = conn.execute(
            """SELECT e.*, o.name AS org_name FROM run_events e
               LEFT JOIN organizations o ON o.id = e.org_id
               WHERE e.run_id = ? ORDER BY e.id DESC LIMIT ?""",
            (run_id, limit),
        ).fetchall()
    return list(reversed(_rows(rows)))


def recent_events(limit: int = 12) -> List[dict]:
    with db() as conn:
        rows = conn.execute(
            """SELECT e.*, o.name AS org_name FROM run_events e
               LEFT JOIN organizations o ON o.id = e.org_id
               ORDER BY e.id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return _rows(rows)


def upsert_round(run_id: int, round_no: int, data: dict) -> None:
    with db() as conn:
        conn.execute(
            """INSERT INTO rounds
               (run_id, round, global_loss, global_accuracy, global_precision, global_recall,
                global_f1, local_accuracy, duration_ms, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(run_id, round) DO UPDATE SET
                 global_loss=excluded.global_loss, global_accuracy=excluded.global_accuracy,
                 global_precision=excluded.global_precision, global_recall=excluded.global_recall,
                 global_f1=excluded.global_f1, local_accuracy=excluded.local_accuracy,
                 duration_ms=excluded.duration_ms""",
            (run_id, round_no, data.get("global_loss"), data.get("global_accuracy"),
             data.get("global_precision"), data.get("global_recall"), data.get("global_f1"),
             data.get("local_accuracy"), data.get("duration_ms"), utc_now()),
        )


def upsert_org_round(run_id: int, round_no: int, org_id: int, data: dict) -> None:
    with db() as conn:
        conn.execute(
            """INSERT INTO org_rounds
               (run_id, round, org_id, local_loss, local_accuracy, local_f1, global_loss,
                global_accuracy, global_f1, participants, samples, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(run_id, round, org_id) DO UPDATE SET
                 local_loss=excluded.local_loss, local_accuracy=excluded.local_accuracy,
                 local_f1=excluded.local_f1, global_loss=excluded.global_loss,
                 global_accuracy=excluded.global_accuracy, global_f1=excluded.global_f1,
                 participants=excluded.participants, samples=excluded.samples""",
            (run_id, round_no, org_id, data.get("local_loss"), data.get("local_accuracy"),
             data.get("local_f1"), data.get("global_loss"), data.get("global_accuracy"),
             data.get("global_f1"), data.get("participants", 1), data.get("samples", 0), utc_now()),
        )


def get_rounds(run_id: int) -> List[dict]:
    with db() as conn:
        return _rows(conn.execute("SELECT * FROM rounds WHERE run_id = ? ORDER BY round", (run_id,)).fetchall())


def patch_round_global(run_id: int, round_no: int, data: dict) -> None:
    with db() as conn:
        conn.execute(
            """UPDATE rounds SET global_loss = ?, global_accuracy = ?, global_precision = ?,
                      global_recall = ?, global_f1 = ?, local_accuracy = COALESCE(?, local_accuracy),
                      duration_ms = COALESCE(?, duration_ms)
               WHERE run_id = ? AND round = ?""",
            (data.get("global_loss"), data.get("global_accuracy"), data.get("global_precision"),
             data.get("global_recall"), data.get("global_f1"), data.get("local_accuracy"),
             data.get("duration_ms"), run_id, round_no),
        )


def patch_org_round_global(run_id: int, round_no: int, org_id: int, data: dict) -> None:
    with db() as conn:
        conn.execute(
            """INSERT INTO org_rounds
               (run_id, round, org_id, local_loss, local_accuracy, local_f1, global_loss,
                global_accuracy, global_f1, participants, samples, created_at)
               VALUES (?, ?, ?, NULL, NULL, NULL, ?, ?, ?, 1, ?, ?)
               ON CONFLICT(run_id, round, org_id) DO UPDATE SET
                 global_loss=excluded.global_loss, global_accuracy=excluded.global_accuracy,
                 global_f1=excluded.global_f1, samples=excluded.samples""",
            (run_id, round_no, org_id, data.get("global_loss"), data.get("global_accuracy"),
             data.get("global_f1"), data.get("samples", 0), utc_now()),
        )


def get_org_rounds(run_id: int) -> List[dict]:
    with db() as conn:
        rows = conn.execute(
            """SELECT r.*, o.name AS org_name, o.color AS org_color, o.slug AS org_slug
               FROM org_rounds r JOIN organizations o ON o.id = r.org_id
               WHERE r.run_id = ? ORDER BY r.round, r.org_id""",
            (run_id,),
        ).fetchall()
    return _rows(rows)


def save_eval(run_id: Optional[int], model_type: str, metrics: dict,
              org_id: Optional[int] = None, replace: bool = False) -> None:
    with db() as conn:
        if replace:
            conn.execute(
                "DELETE FROM model_evals WHERE run_id IS ? AND model_type = ? AND org_id IS ?",
                (run_id, model_type, org_id),
            )
        conn.execute(
            """INSERT INTO model_evals
               (run_id, model_type, org_id, accuracy, precision, recall, f1, loss, roc_auc,
                attack_precision, attack_recall, attack_f1, own_test_accuracy, own_test_f1,
                samples, per_class, confusion, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, model_type, org_id, metrics.get("accuracy"), metrics.get("precision"),
             metrics.get("recall"), metrics.get("f1"), metrics.get("loss"),
             metrics.get("roc_auc"), metrics.get("attack_precision"), metrics.get("attack_recall"),
             metrics.get("attack_f1"), metrics.get("own_test_accuracy"), metrics.get("own_test_f1"),
             metrics.get("samples"),
             _dumps(metrics.get("per_class", {})), _dumps(metrics.get("confusion", [])), utc_now()),
        )


def get_evals(run_id: int, model_type: Optional[str] = None) -> List[dict]:
    sql = """SELECT e.*, o.name AS org_name, o.slug AS org_slug, o.color AS org_color
             FROM model_evals e LEFT JOIN organizations o ON o.id = e.org_id
             WHERE e.run_id = ?"""
    params: List[Any] = [run_id]
    if model_type:
        sql += " AND e.model_type = ?"
        params.append(model_type)
    sql += " ORDER BY e.id"
    with db() as conn:
        rows = conn.execute(sql, params).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["per_class"] = _loads(item.get("per_class"), {})
        item["confusion"] = _loads(item.get("confusion"), [])
        out.append(item)
    return out


def get_latest_global_model_info() -> Optional[dict]:
    with db() as conn:
        row = conn.execute(
            """SELECT e.*, r.finished_at, r.rounds_completed FROM model_evals e
               JOIN training_runs r ON r.id = e.run_id
               WHERE e.model_type = 'global_audit' AND e.run_id IS NOT NULL
               ORDER BY e.id DESC LIMIT 1"""
        ).fetchone()
    if not row:
        return None
    info = dict(row)
    info["per_class"] = _loads(info.get("per_class"), {})
    return info


# ---------------------------------------------------------------------------
# detections + alerts
# ---------------------------------------------------------------------------

def insert_detections(batch_id: str, run_id: Optional[int], records: List[dict]) -> None:
    with db() as conn:
        conn.executemany(
            """INSERT INTO detections
               (batch_id, run_id, org_id, flow_id, src_ip, dst_ip, protocol, predicted_class,
                actual_label, confidence, severity, is_attack, threat_score, detected_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (batch_id, run_id, r["org_id"], r.get("flow_id"), r.get("src_ip"),
                 r.get("dst_ip"), r.get("protocol"), r["predicted_class"], r.get("actual_label"),
                 r["confidence"], r["severity"], int(r["is_attack"]), r["threat_score"],
                 r.get("detected_at") or utc_now())
                for r in records
            ],
        )


def add_alerts(rows: List[dict]) -> None:
    if not rows:
        return
    with db() as conn:
        conn.executemany(
            """INSERT INTO alerts (org_id, batch_id, severity, category, title, message, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, 'open', ?)""",
            [(r["org_id"], r.get("batch_id"), r["severity"], r["category"], r["title"],
              r["message"], r.get("created_at") or utc_now()) for r in rows],
        )


def detection_summary() -> dict:
    with db() as conn:
        total = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        attacks = conn.execute("SELECT COUNT(*) FROM detections WHERE is_attack = 1").fetchone()[0]
        batches = conn.execute("SELECT COUNT(DISTINCT batch_id) FROM detections").fetchone()[0]
        by_class = _rows(conn.execute(
            "SELECT predicted_class AS label, COUNT(*) AS count FROM detections GROUP BY 1 ORDER BY count DESC"
        ).fetchall())
        by_severity = _rows(conn.execute(
            "SELECT severity AS label, COUNT(*) AS count FROM detections GROUP BY 1"
        ).fetchall())
        by_org = _rows(conn.execute(
            """SELECT o.id, o.name, o.color, COUNT(d.id) AS total,
                      SUM(CASE WHEN d.is_attack = 1 THEN 1 ELSE 0 END) AS attacks
               FROM organizations o LEFT JOIN detections d ON d.org_id = o.id
               GROUP BY o.id ORDER BY o.id"""
        ).fetchall())
        avg_conf = conn.execute(
            "SELECT COALESCE(AVG(confidence), 0) FROM detections WHERE is_attack = 1"
        ).fetchone()[0]
        latest_batch = conn.execute(
            "SELECT batch_id, MAX(detected_at) AS ts FROM detections GROUP BY batch_id ORDER BY ts DESC LIMIT 1"
        ).fetchone()
    return {
        "total": int(total),
        "attacks": int(attacks),
        "normal": int(total - attacks),
        "batches": int(batches),
        "detection_rate": round(attacks / total, 4) if total else 0.0,
        "avg_attack_confidence": round(float(avg_conf or 0), 4),
        "by_class": by_class,
        "by_severity": by_severity,
        "by_org": by_org,
        "latest_batch": dict(latest_batch) if latest_batch else None,
    }


def list_detections(limit: int = 100, org_id: Optional[int] = None,
                    severity: Optional[str] = None, attacks_only: bool = False,
                    batch_id: Optional[str] = None) -> List[dict]:
    sql = """SELECT d.*, o.name AS org_name, o.color AS org_color
             FROM detections d JOIN organizations o ON o.id = d.org_id WHERE 1=1"""
    params: List[Any] = []
    if org_id:
        sql += " AND d.org_id = ?"
        params.append(org_id)
    if severity:
        sql += " AND d.severity = ?"
        params.append(severity)
    if attacks_only:
        sql += " AND d.is_attack = 1"
    if batch_id:
        sql += " AND d.batch_id = ?"
        params.append(batch_id)
    sql += " ORDER BY d.id DESC LIMIT ?"
    params.append(limit)
    with db() as conn:
        return _rows(conn.execute(sql, params).fetchall())


def list_alerts(limit: int = 100, status: Optional[str] = None) -> List[dict]:
    sql = """SELECT a.*, o.name AS org_name, o.color AS org_color
             FROM alerts a JOIN organizations o ON o.id = a.org_id WHERE 1=1"""
    params: List[Any] = []
    if status:
        sql += " AND a.status = ?"
        params.append(status)
    sql += " ORDER BY a.id DESC LIMIT ?"
    params.append(limit)
    with db() as conn:
        return _rows(conn.execute(sql, params).fetchall())


def acknowledge_alert(alert_id: int) -> bool:
    with db() as conn:
        cur = conn.execute("UPDATE alerts SET status = 'acknowledged' WHERE id = ?", (alert_id,))
        return cur.rowcount > 0


def alert_counts() -> dict:
    with db() as conn:
        row = conn.execute(
            """SELECT COUNT(*) AS total,
                      SUM(CASE WHEN status = 'open' THEN 1 ELSE 0 END) AS open,
                      SUM(CASE WHEN status = 'open' AND severity = 'Critical' THEN 1 ELSE 0 END) AS critical
               FROM alerts"""
        ).fetchone()
    return dict(row) if row else {"total": 0, "open": 0, "critical": 0}


# ---------------------------------------------------------------------------
# aggregate views
# ---------------------------------------------------------------------------

def overview_payload() -> dict:
    orgs = list_organizations()
    fed_run = latest_completed_run("federated")
    baseline = latest_completed_run("local_baseline")
    active = get_active_run()
    fed_evals = get_evals(fed_run["id"], "global") if fed_run else []
    audit_eval = get_evals(fed_run["id"], "global_audit") if fed_run else []
    baseline_evals = get_evals(baseline["id"], "local") if baseline else []
    latest_global = get_latest_global_model_info()
    detections = detection_summary()
    counts = alert_counts()

    avg_local = (
        sum(e.get("accuracy") or 0 for e in baseline_evals) / len(baseline_evals)
        if baseline_evals else None
    )
    global_acc = (audit_eval[-1].get("accuracy") if audit_eval else None) or (
        fed_evals[0].get("accuracy") if fed_evals else None
    )
    rounds = get_rounds(fed_run["id"]) if fed_run else []
    org_rounds = get_org_rounds(fed_run["id"]) if fed_run else []

    return {
        "organizations": orgs,
        "counts": {
            "organizations": len(orgs),
            "ready_organizations": sum(1 for o in orgs if o.get("status") == "ready"),
            "total_samples": sum(o.get("samples") or 0 for o in orgs),
            "rounds_completed": fed_run.get("rounds_completed") if fed_run else 0,
            "detections": detections["total"],
            "attacks_detected": detections["attacks"],
            "open_alerts": counts.get("open") or 0,
            "critical_alerts": counts.get("critical") or 0,
        },
        "active_run": active,
        "federated_run": fed_run,
        "baseline_run": baseline,
        "latest_global": latest_global,
        "performance": {
            "global_accuracy": global_acc,
            "global_f1": audit_eval[-1].get("f1") if audit_eval else None,
            "global_precision": audit_eval[-1].get("precision") if audit_eval else None,
            "global_recall": audit_eval[-1].get("recall") if audit_eval else None,
            "avg_local_accuracy": round(avg_local, 6) if avg_local is not None else None,
            "improvement": round((global_acc or 0) - avg_local, 6) if (global_acc and avg_local) else None,
        },
        "rounds": rounds,
        "org_rounds": org_rounds,
        "detection_summary": detections,
        "recent_alerts": list_alerts(limit=6, status="open"),
        "recent_events": recent_events(limit=10),
        "recent_detections": list_detections(limit=8),
        "alert_counts": counts,
    }


def security_payload() -> dict:
    with db() as conn:
        by_class = _rows(conn.execute(
            """SELECT predicted_class AS label, COUNT(*) AS count,
                      SUM(CASE WHEN is_attack = 1 THEN 1 ELSE 0 END) AS attacks
               FROM detections GROUP BY predicted_class ORDER BY count DESC"""
        ).fetchall())
        by_severity = _rows(conn.execute(
            "SELECT severity AS label, COUNT(*) AS count FROM detections GROUP BY severity"
        ).fetchall())
        by_day = _rows(conn.execute(
            """SELECT substr(detected_at, 1, 10) AS day, COUNT(*) AS total,
                      SUM(CASE WHEN is_attack = 1 THEN 1 ELSE 0 END) AS attacks
               FROM detections GROUP BY day ORDER BY day DESC LIMIT 14"""
        ).fetchall())
        top_sources = _rows(conn.execute(
            """SELECT src_ip, COUNT(*) AS hits, MAX(severity) AS severity,
                      COUNT(DISTINCT org_id) AS orgs
               FROM detections WHERE is_attack = 1
               GROUP BY src_ip ORDER BY hits DESC LIMIT 8"""
        ).fetchall())
        by_org = _rows(conn.execute(
            """SELECT o.name, o.color,
                      SUM(CASE WHEN d.is_attack = 1 THEN 1 ELSE 0 END) AS attacks,
                      COUNT(d.id) AS total
               FROM organizations o LEFT JOIN detections d ON d.org_id = o.id
               GROUP BY o.id ORDER BY attacks DESC"""
        ).fetchall())
        rows = conn.execute(
            """SELECT substr(detected_at, 1, 13) AS hour,
                      SUM(CASE WHEN is_attack = 1 THEN 1 ELSE 0 END) AS attacks,
                      COUNT(*) AS total
               FROM detections GROUP BY hour ORDER BY hour DESC LIMIT 24"""
        ).fetchall()
    timeline = list(reversed(_rows(rows)))
    return {
        "by_class": by_class,
        "by_severity": by_severity,
        "timeline": timeline,
        "by_day": list(reversed(by_day)),
        "top_sources": top_sources,
        "by_org": by_org,
        "alerts": list_alerts(limit=50),
        "counts": alert_counts(),
        "summary": detection_summary(),
    }


def organization_detail(org_id: int) -> Optional[dict]:
    org = get_organization(org_id)
    if not org:
        return None
    with db() as conn:
        dataset = conn.execute("SELECT * FROM datasets WHERE org_id = ?", (org_id,)).fetchone()
        eval_rows = conn.execute(
            """SELECT e.*, r.kind AS run_kind, r.rounds_completed
               FROM model_evals e LEFT JOIN training_runs r ON r.id = e.run_id
               WHERE e.org_id = ? ORDER BY e.id DESC LIMIT 8""",
            (org_id,),
        ).fetchall()
    evals = []
    for row in eval_rows:
        item = dict(row)
        item["per_class"] = _loads(item.get("per_class"), {})
        item["confusion"] = _loads(item.get("confusion"), [])
        evals.append(item)
    return {
        "organization": org,
        "dataset": dict(dataset) if dataset else None,
        "evals": evals,
        "detections": list_detections(limit=15, org_id=org_id),
        "alerts": [a for a in list_alerts(limit=30) if a["org_id"] == org_id][:10],
    }


def performance_payload() -> dict:
    fed_run = latest_completed_run("federated")
    baseline = latest_completed_run("local_baseline")
    if not fed_run:
        return {"federated_run": None, "baseline_run": baseline, "comparison": [], "rounds": [],
                "audit": None, "per_class": {}}
    evals_global = get_evals(fed_run["id"], "global")
    evals_local_fed = get_evals(fed_run["id"], "local")
    audit = get_evals(fed_run["id"], "global_audit")
    baseline_evals = get_evals(baseline["id"], "local") if baseline else []
    baseline_by_org = {(e.get("org_id")): e for e in baseline_evals}
    global_by_org = {(e.get("org_id")): e for e in evals_global}
    local_fed_by_org = {(e.get("org_id")): e for e in evals_local_fed}
    rounds = get_rounds(fed_run["id"])
    orgs = list_organizations()

    comparison = []
    for org in orgs:
        global_eval = global_by_org.get(org["id"])
        local_eval = baseline_by_org.get(org["id"])
        fed_local = local_fed_by_org.get(org["id"])
        if not global_eval and not local_eval:
            continue
        global_acc = (global_eval or {}).get("accuracy")
        # Compare like with like: both models are scored on this silo's own
        # held-out split.  The baseline stores that score as own_test_accuracy;
        # the federated global evaluation on the client is the same split.
        local_acc = (local_eval or {}).get("own_test_accuracy") or (local_eval or {}).get("accuracy")
        local_f1 = (local_eval or {}).get("own_test_f1") or (local_eval or {}).get("f1")
        comparison.append({
            "org_id": org["id"],
            "org_name": org["name"],
            "org_slug": org["slug"],
            "color": org["color"],
            "samples": (global_eval or local_eval or {}).get("samples"),
            "local": local_eval,
            "local_federated": fed_local,
            "global": global_eval,
            "baseline_accuracy": local_acc,
            "baseline_f1": local_f1,
            "delta_accuracy": (
                round(global_acc - local_acc, 4)
                if global_eval and local_eval and local_acc is not None else None
            ),
        })

    return {
        "federated_run": fed_run,
        "baseline_run": baseline,
        "audit": audit[-1] if audit else None,
        "comparison": comparison,
        "rounds": rounds,
        "events": list_events(fed_run["id"], limit=40),
    }
