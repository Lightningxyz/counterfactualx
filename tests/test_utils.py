import unittest

import numpy as np

from utils import is_valid, is_valid_batch, l1_distance, normalized_distance


class UtilsTestCase(unittest.TestCase):
    def test_l1_distance_uses_weights(self):
        x1 = np.array([1.0, 2.0])
        x2 = np.array([3.0, 1.0])
        weights = np.array([2.0, 0.5])
        self.assertAlmostEqual(l1_distance(x1, x2, weights), 4.5)

    def test_is_valid_and_batch_respect_bounds_and_immutability(self):
        constraints = {
            "immutable": [True, False],
            "min": np.array([1.0, 0.0]),
            "max": np.array([1.0, 2.0]),
            "original": np.array([1.0, 1.0]),
        }

        self.assertTrue(is_valid(np.array([1.0, 2.0]), constraints))
        self.assertFalse(is_valid(np.array([0.0, 1.0]), constraints))

        batch = np.array([
            [1.0, 1.5],
            [0.0, 1.0],
            [1.0, 3.0],
        ])
        mask = is_valid_batch(batch, constraints)
        np.testing.assert_array_equal(mask, np.array([True, False, False]))

    def test_normalized_distance_handles_numeric_and_categorical_features(self):
        metadata = {
            "income": type("Meta", (), {"kind": "numeric", "raw_min": 0.0, "raw_max": 100.0, "step": 10.0}),
            "status": type("Meta", (), {"kind": "categorical"}),
        }
        original = {"income": 20.0, "status": "low"}
        candidate = {"income": 50.0, "status": "high"}
        self.assertAlmostEqual(normalized_distance(original, candidate, metadata), 1.3)


if __name__ == "__main__":
    unittest.main()
