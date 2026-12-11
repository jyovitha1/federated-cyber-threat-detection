"""Data generation, preprocessing and model smoke tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from fl_core.data import (
    FlowPreprocessor,
    class_weights,
    generate_synthetic_dataset,
    load_split,
    prepare_dataset,
)
from fl_core.model import (
    build_model,
    evaluate_model,
    get_parameters,
    set_parameters,
    train_model,
)
from fl_core.schema import CLASSES, NUM_CLASSES


class DataTests(unittest.TestCase):
    def test_synthetic_generator_shape_and_labels(self):
        df = generate_synthetic_dataset(
            "unit-test-org", n_samples=900, seed=1234,
            priors={c: 1.0 for c in CLASSES}, org_index=0,
        )
        self.assertEqual(len(df), 900)
        self.assertTrue(set(df["Label"]).issubset(set(CLASSES)))
        self.assertIn("flow_id", df.columns)
        self.assertIn("source_ip", df.columns)
        self.assertIn("destination_ip", df.columns)

    def test_prepare_creates_finite_tensors(self):
        df = generate_synthetic_dataset(
            "unit-test-org", n_samples=900, seed=99,
            priors={c: 1.0 for c in CLASSES}, org_index=1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            prepared = prepare_dataset(df, "unit-test-org", Path(tmp), test_size=0.25, seed=7)
            X_train, y_train = load_split(prepared.train_path)
            X_test, y_test = load_split(prepared.test_path)
            self.assertEqual(X_train.shape[1], 32)
            self.assertEqual(X_train.shape[0] + X_test.shape[0], len(df))
            self.assertTrue(np.isfinite(X_train).all())
            self.assertTrue(np.isfinite(X_test).all())
            self.assertTrue(set(np.unique(y_train)).issubset(set(range(NUM_CLASSES))))

    def test_preprocessor_is_deterministic(self):
        df = generate_synthetic_dataset("unit-test-org", 300, seed=5)
        pre = FlowPreprocessor().fit(df)
        a = pre.transform(df)
        b = pre.transform(df)
        self.assertTrue(np.allclose(a, b))
        self.assertEqual(a.shape[1], 32)

    def test_class_weights_favour_rare_classes(self):
        y = np.array([0] * 100 + [1] * 20 + [2] * 5)
        weights = class_weights(y, NUM_CLASSES)
        self.assertGreater(weights[2], weights[1])
        self.assertGreater(weights[1], weights[0])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = generate_synthetic_dataset(
            "model-test-org", n_samples=1200, seed=321,
            priors={c: 1.0 for c in CLASSES}, org_index=2,
        )
        cls.tmp = tempfile.TemporaryDirectory()
        prepared = prepare_dataset(df, "model-test-org", Path(cls.tmp.name), test_size=0.25, seed=11)
        cls.X_train, cls.y_train = load_split(prepared.train_path)
        cls.X_test, cls.y_test = load_split(prepared.test_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_parameter_round_trip(self):
        model = build_model(seed=1)
        params = get_parameters(model)
        clone = build_model(seed=2)
        set_parameters(clone, params)
        for a, b in zip(get_parameters(model), get_parameters(clone)):
            self.assertTrue(np.array_equal(a, b))

    def test_training_improves_on_a_small_sample(self):
        model = build_model(seed=42)
        result = train_model(
            model, self.X_train, self.y_train, epochs=3, batch_size=128,
            lr=1e-3, class_weight=class_weights(self.y_train, NUM_CLASSES), seed=42,
        )
        self.assertLess(result["train_loss"], 5.0)
        metrics = evaluate_model(model, self.X_test, self.y_test, compute_roc=True)
        self.assertGreater(metrics["accuracy"], 0.75)
        self.assertGreaterEqual(metrics["f1"], 0.5)
        self.assertIn("per_class", metrics)
        self.assertEqual(len(metrics["confusion"]), NUM_CLASSES)


if __name__ == "__main__":
    unittest.main()
