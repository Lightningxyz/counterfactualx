import unittest

import numpy as np

from counterfactual import generate_counterfactuals
from model import FeatureMetadata


class DummyEstimator:
    def __init__(self):
        self.coef_ = np.array([[1.5, 1.0, 0.2]])


class DummyPredictor:
    def __init__(self):
        self.model = DummyEstimator()

    def _predict_one(self, item):
        good_credit = item["income"] >= 60 and item["employment"] == "stable"
        prediction = 1 if good_credit else 0
        confidence = 0.9 if good_credit else 0.85
        probabilities = np.array([1 - confidence, confidence]) if good_credit else np.array([confidence, 1 - confidence])
        return prediction, probabilities

    def predict_from_raw(self, item):
        return self._predict_one(item)

    def predict_batch_from_raw(self, items):
        predictions = []
        probabilities = []
        for item in items:
            pred, prob = self._predict_one(item)
            predictions.append(pred)
            probabilities.append(prob)
        return np.array(predictions), np.array(probabilities)


class CounterfactualTestCase(unittest.TestCase):
    def test_generate_counterfactuals_finds_actionable_changes(self):
        predictor = DummyPredictor()
        metadata = {
            "income": FeatureMetadata(
                name="income",
                kind="numeric",
                default=50.0,
                raw_min=0.0,
                raw_max=100.0,
                step=10.0,
            ),
            "employment": FeatureMetadata(
                name="employment",
                kind="categorical",
                default="temporary",
                categories=["temporary", "stable"],
            ),
            "age": FeatureMetadata(
                name="age",
                kind="numeric",
                default=30.0,
                raw_min=18.0,
                raw_max=80.0,
                step=1.0,
                mutable=False,
            ),
        }
        raw_input = {"income": 40.0, "employment": "temporary", "age": 30.0}

        results = generate_counterfactuals(
            raw_input,
            predictor=predictor,
            metadata=metadata,
            feature_names=["income", "employment", "age"],
            k=2,
            max_changes=2,
        )

        self.assertTrue(results)
        top = results[0]
        self.assertEqual(top["prediction"], 1)
        self.assertIn("income", top["changes"])
        self.assertIn("employment", top["changes"])
        self.assertNotIn("age", top["changes"])


if __name__ == "__main__":
    unittest.main()
