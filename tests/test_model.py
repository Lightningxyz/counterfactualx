import unittest

import numpy as np

import model


class ModelIntegrationTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model.init_model()

    def test_default_input_matches_feature_schema(self):
        defaults = model.build_default_input()
        self.assertEqual(set(defaults.keys()), set(model.feature_names))

        validated = model.validate_input(defaults)
        self.assertEqual(set(validated.keys()), set(model.feature_names))

    def test_predict_from_raw_returns_binary_prediction_and_probabilities(self):
        defaults = model.build_default_input()
        pred, prob = model.predict_from_raw(defaults)
        self.assertIn(pred, {0, 1})
        self.assertEqual(prob.shape, (2,))
        self.assertAlmostEqual(float(np.sum(prob)), 1.0, places=6)

    def test_invalid_categorical_value_raises_helpful_error(self):
        defaults = model.build_default_input()
        categorical = next(name for name in model.feature_names if name in model.encoders)
        defaults[categorical] = "NOT_A_REAL_CATEGORY"

        with self.assertRaises(ValueError):
            model.validate_input(defaults)


if __name__ == "__main__":
    unittest.main()
