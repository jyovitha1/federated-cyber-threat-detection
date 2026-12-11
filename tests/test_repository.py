"""Repository and database-payload tests on an isolated temporary database."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import app.database as database
from app import repository
from app.database import utc_now
from fl_core.data import ORG_CATALOG


class RepositoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.original_path = database.DB_PATH
        database.DB_PATH = Path(self.tmp.name) / "test.db"
        database.init_db()
        repository.seed_organizations(ORG_CATALOG)
        self.org = repository.list_organizations()[0]

    def tearDown(self):
        database.DB_PATH = self.original_path
        self.tmp.cleanup()

    def _make_dataset(self, org_id: int) -> None:
        repository.upsert_dataset(org_id, {
            "dataset_name": "unit-test",
            "source_type": "synthetic",
            "total_samples": 1000,
            "train_samples": 800,
            "test_samples": 200,
            "feature_count": 32,
            "class_count": 7,
            "class_distribution": {"Normal": 600, "DoS/DDoS": 400},
            "train_path": "train.npz",
            "test_path": "test.npz",
            "meta_path": "meta.csv",
            "preprocessor_path": "pre.joblib",
            "prepared_at": utc_now(),
        })

    def test_seed_and_dataset_metadata(self):
        self.assertEqual(len(repository.list_organizations()), 3)
        self._make_dataset(self.org["id"])
        refreshed = repository.get_organization(self.org["id"])
        self.assertEqual(refreshed["status"], "ready")
        self.assertEqual(refreshed["class_distribution"]["Normal"], 600)

    def test_runs_rounds_and_evaluations(self):
        self._make_dataset(self.org["id"])
        fed_id = repository.create_run(kind="federated", rounds_requested=1)
        repository.update_run(fed_id, status="completed", rounds_completed=1, finished_at=utc_now())
        repository.upsert_round(fed_id, 1, {
            "global_loss": 0.1, "global_accuracy": 0.95, "global_precision": 0.94,
            "global_recall": 0.96, "global_f1": 0.95, "local_accuracy": 0.94,
            "duration_ms": 1500,
        })
        repository.save_eval(fed_id, "global_audit", {
            "accuracy": 0.96, "precision": 0.95, "recall": 0.97, "f1": 0.96,
            "loss": 0.2, "roc_auc": 0.99, "attack_precision": 0.97,
            "attack_recall": 0.98, "attack_f1": 0.975, "samples": 200,
            "per_class": {"Normal": {"precision": 0.99, "recall": 0.98, "f1": 0.985, "support": 100}},
            "confusion": [[98, 2], [1, 99]],
        })
        repository.save_eval(fed_id, "global", {
            "accuracy": 0.99, "f1": 0.99, "samples": 200, "per_class": {}, "confusion": [],
        }, org_id=self.org["id"])
        repository.add_event(fed_id, "unit-test event")

        self.assertEqual(len(repository.get_rounds(fed_id)), 1)
        self.assertEqual(len(repository.get_evals(fed_id, "global_audit")), 1)
        self.assertEqual(repository.get_evals(fed_id, "global")[0]["org_id"], self.org["id"])
        self.assertTrue(any(e["message"] == "unit-test event" for e in repository.list_events(fed_id)))

    def test_local_vs_global_comparison_uses_same_silo_holdout(self):
        self._make_dataset(self.org["id"])
        baseline_id = repository.create_run(kind="local_baseline")
        repository.update_run(baseline_id, status="completed", finished_at=utc_now())
        repository.save_eval(baseline_id, "local", {
            "accuracy": 0.97, "f1": 0.96, "own_test_accuracy": 0.98,
            "own_test_f1": 0.97, "samples": 200, "per_class": {}, "confusion": [],
        }, org_id=self.org["id"])

        fed_id = repository.create_run(kind="federated", rounds_requested=1)
        repository.update_run(fed_id, status="completed", rounds_completed=1, finished_at=utc_now())
        repository.save_eval(fed_id, "global", {
            "accuracy": 0.99, "f1": 0.985, "samples": 200, "per_class": {}, "confusion": [],
        }, org_id=self.org["id"])
        repository.save_eval(fed_id, "global_audit", {
            "accuracy": 0.96, "f1": 0.95, "samples": 200, "per_class": {}, "confusion": [],
        })

        payload = repository.performance_payload()
        self.assertEqual(payload["audit"]["accuracy"], 0.96)
        comparison = payload["comparison"]
        self.assertEqual(len(comparison), 1)
        self.assertAlmostEqual(comparison[0]["baseline_accuracy"], 0.98)
        self.assertAlmostEqual(comparison[0]["delta_accuracy"], 0.01)

    def test_detection_summary_and_alerts(self):
        self._make_dataset(self.org["id"])
        repository.insert_detections("batch-test", None, [
            {
                "org_id": self.org["id"], "flow_id": "f1", "src_ip": "10.0.0.1",
                "dst_ip": "10.0.0.2", "protocol": "TCP", "predicted_class": "Normal",
                "actual_label": "Normal", "confidence": 0.99, "severity": "Info",
                "is_attack": 0, "threat_score": 1,
            },
            {
                "org_id": self.org["id"], "flow_id": "f2", "src_ip": "10.0.0.3",
                "dst_ip": "10.0.0.4", "protocol": "TCP", "predicted_class": "Bot",
                "actual_label": "Bot", "confidence": 0.95, "severity": "High",
                "is_attack": 1, "threat_score": 70,
            },
        ])
        repository.add_alerts([{
            "org_id": self.org["id"], "batch_id": "batch-test", "severity": "High",
            "category": "Bot", "title": "Bot activity", "message": "C2 beacon detected",
        }])

        summary = repository.detection_summary()
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["attacks"], 1)
        self.assertEqual(repository.alert_counts()["open"], 1)

        alert = repository.list_alerts(limit=1)[0]
        self.assertTrue(repository.acknowledge_alert(alert["id"]))
        self.assertEqual(repository.alert_counts()["open"], 0)

    def test_overview_payload_has_ui_keys(self):
        payload = repository.overview_payload()
        for key in (
            "organizations", "counts", "active_run", "federated_run", "baseline_run",
            "latest_global", "performance", "rounds", "org_rounds", "detection_summary",
            "recent_alerts", "recent_events", "recent_detections", "alert_counts",
        ):
            self.assertIn(key, payload)


if __name__ == "__main__":
    unittest.main()
