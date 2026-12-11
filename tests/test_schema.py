"""Schema, taxonomy and risk-scoring tests."""

from __future__ import annotations

import unittest

from fl_core.schema import (
    CLASSES,
    CLASS_INDEX,
    FEATURE_COLUMNS,
    NUM_CLASSES,
    RAW_FEATURES,
    DERIVED_FEATURES,
    map_label,
    severity_for,
    threat_score,
)


class SchemaTests(unittest.TestCase):
    def test_feature_space_is_32_dimensions(self):
        self.assertEqual(len(RAW_FEATURES), 30)
        self.assertEqual(len(DERIVED_FEATURES), 2)
        self.assertEqual(len(FEATURE_COLUMNS), 32)
        self.assertEqual(len(set(FEATURE_COLUMNS)), 32, "feature names must be unique")

    def test_class_taxonomy(self):
        self.assertEqual(len(CLASSES), 7)
        self.assertEqual(NUM_CLASSES, 7)
        self.assertEqual(CLASS_INDEX["Normal"], 0)
        self.assertEqual(CLASS_INDEX["Infiltration"], 6)

    def test_cicids_label_mapping(self):
        self.assertEqual(map_label("BENIGN", "cicids2017"), "Normal")
        self.assertEqual(map_label("DoS Hulk", "cicids2017"), "DoS/DDoS")
        self.assertEqual(map_label("PortScan", "cicids2017"), "Port Scan")
        self.assertEqual(map_label("FTP-Patator", "cicids2017"), "Brute Force")
        self.assertEqual(map_label("Web Attack - XSS", "cicids2017"), "Web Attack")
        self.assertEqual(map_label("Infiltration", "cicids2017"), "Infiltration")

    def test_unsw_label_mapping(self):
        self.assertEqual(map_label("Normal", "unsw-nb15"), "Normal")
        self.assertEqual(map_label("Reconnaissance", "unsw-nb15"), "Port Scan")
        self.assertEqual(map_label("Analysis", "unsw-nb15"), "Port Scan")
        self.assertEqual(map_label("Password", "unsw-nb15"), "Brute Force")
        self.assertEqual(map_label("Generic", "unsw-nb15"), "Bot")
        self.assertEqual(map_label("Exploits", "unsw-nb15"), "Web Attack")

    def test_canonical_labels_pass_through(self):
        # The synthetic generator writes canonical names; the mapper must accept
        # them instead of returning None.
        for name in CLASSES:
            self.assertEqual(map_label(name), name)

    def test_unknown_labels_are_dropped(self):
        self.assertIsNone(map_label("some-new-attack-2030"))

    def test_severity_and_threat_score_bounds(self):
        self.assertEqual(severity_for("Normal", 0.99), "Info")
        self.assertEqual(severity_for("Infiltration", 0.99), "Critical")
        self.assertEqual(severity_for("Port Scan", 0.2), "Low")
        for label in CLASSES:
            for confidence in (0.0, 0.35, 0.7, 1.0):
                score = threat_score(label, confidence)
                self.assertGreaterEqual(score, 0)
                self.assertLessEqual(score, 100)


if __name__ == "__main__":
    unittest.main()
