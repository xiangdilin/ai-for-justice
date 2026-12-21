"""Numerical checks with small synthetic matrices."""

import unittest
import numpy as np
from threadpoolctl import threadpool_limits
import factorization as model


class FactorizationTests(unittest.TestCase):
    def test_factors(self):
        X = np.random.default_rng(10).normal(size=(12, 4))
        K = X @ X.T
        Y = model.one_hot_encode(np.arange(12) % 2)
        with threadpool_limits(limits=1):
            W, G, errors = model.convex_kernel_ssnmf(
                K, Y, 0.5, 3, max_iter=8, return_errors=True
            )
            plain = model.convex_kernel_ssnmf(K, rank_k=3, max_iter=8)
            zero = model.convex_kernel_ssnmf(K, Y, 0, 3, max_iter=8)
        self.assertEqual(W.shape, (12, 3))
        self.assertEqual(G.shape, (3, 12))
        for a, b in zip(plain, zero):
            np.testing.assert_allclose(a, b)
        for matrix in (W, G, errors):
            self.assertTrue(np.isfinite(matrix).all() and np.min(matrix) >= 0)
        augmented = np.column_stack((X, np.sqrt(0.5) * Y)).T
        self.assertAlmostEqual(
            errors[-1], np.linalg.norm(augmented - augmented @ W @ G)
        )

    def test_projection(self):
        W = np.arange(12).reshape(6, 2)
        G = np.array([[1.0, 2.0, -1.0], [3.0, 4.0, 2.0]])
        result = model.reconstruct_g_test_kernel(np.eye(6), (W @ G).T, W)
        np.testing.assert_allclose(result, G, atol=1e-9)
