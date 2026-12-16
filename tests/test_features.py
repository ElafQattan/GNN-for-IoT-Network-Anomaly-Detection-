import unittest

import numpy as np

from gnn_iot.features import entropy_by, hist_entropy


class EntropyFeaturesTest(unittest.TestCase):
    def test_entropy_by_is_zero_for_uniform_groups(self) -> None:
        node = np.array([0, 0, 1, 1])
        value = np.array([2, 2, 7, 7])

        result = entropy_by(node, value, 2)

        np.testing.assert_array_equal(result, np.zeros(2, dtype=np.float32))

    def test_entropy_by_measures_spread(self) -> None:
        node = np.array([0, 0, 0, 1])
        value = np.array([0, 1, 2, 0])

        result = entropy_by(node, value, 2)

        self.assertAlmostEqual(float(result[0]), 1.5849625, places=5)
        self.assertAlmostEqual(float(result[1]), 0.0, places=6)

    def test_hist_entropy(self) -> None:
        self.assertAlmostEqual(hist_entropy(np.array([0, 1])), 1.0)
        self.assertAlmostEqual(hist_entropy(np.array([0, 0, 0])), 0.0)


if __name__ == "__main__":
    unittest.main()
