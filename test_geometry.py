import unittest
import numpy as np
from geometry import agreement, interaction, k0, kr, probabilities
from experiment import grid_counts, history_counts


class GeometryTests(unittest.TestCase):
    def test_kernels(self):
        rng = np.random.default_rng(4)
        p = probabilities(rng.integers(0, 10, (7, 5, 8)), np.ones(8))
        r = interaction(p)
        np.testing.assert_allclose(r.mean(0), 0, atol=1e-12)
        np.testing.assert_allclose(r.mean(1), 0, atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(kr(p)).min(), -1e-12)
        np.testing.assert_allclose(np.diag(k0(p[:, 0])), 1)
        self.assertAlmostEqual(agreement(kr(p), kr(p)), 1)
        np.testing.assert_allclose(kr(np.repeat(p[:1], 7, axis=0)), 0, atol=1e-12)

    def test_counts(self):
        x = np.array([1, 2, 3, 1, 2, 3, 2, 1])
        for length in (1, 2):
            histories = np.arange(4**length)
            actions = np.arange(4)
            g = grid_counts(x, 4, length, histories, actions)
            h = history_counts(x, 4, length, histories)
            expected_g = np.zeros_like(g)
            expected_h = np.zeros_like(h)
            for i in range(len(x)-length):
                code = x[i] if length == 1 else x[i]*4+x[i+1]
                expected_h[code, x[i+length]] += 1
                if i+length+1 < len(x):
                    expected_g[code, x[i+length], x[i+length+1]] += 1
            np.testing.assert_array_equal(g, expected_g)
            np.testing.assert_array_equal(h, expected_h)


if __name__ == '__main__':
    unittest.main()
