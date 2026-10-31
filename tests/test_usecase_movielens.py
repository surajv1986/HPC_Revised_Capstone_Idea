"""Tests for the MovieLens use-case helpers (no download, no binary needed)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "usecase" / "movielens"))
from movielens_similarity import (centre_users, item_vectors, overlap, pad, precision_at_k, rating_matrix,
                                  size_subset, top_k)


class UseCaseTests(unittest.TestCase):
    def setUp(self):
        # 3 users x 4 movies; 0 = unrated.
        self.triples = np.array([[0, 0, 5], [0, 1, 3], [1, 0, 4], [1, 2, 2], [2, 1, 5], [2, 2, 1], [2, 3, 3]])
        self.ratings = rating_matrix(self.triples, users=3, items=4)

    def test_centring_ignores_unrated_entries(self):
        centred = centre_users(self.ratings)
        np.testing.assert_allclose(centred[0], [1, -1, 0, 0])
        np.testing.assert_allclose(centred[2], [0, 2, -2, 0])
        np.testing.assert_allclose(centred.sum(axis=1), 0, atol=1e-12)

    def test_item_vectors_are_unit_length_or_zero(self):
        x = item_vectors(centre_users(self.ratings))
        self.assertEqual(x.shape, (4, 3))
        norms = np.linalg.norm(x, axis=1)
        np.testing.assert_allclose(norms[norms > 0], 1.0)
        similarity = x @ x.T
        self.assertTrue(np.all(similarity <= 1 + 1e-12))

    def test_padding_keeps_the_real_block(self):
        x = item_vectors(centre_users(self.ratings))
        n = 8
        c = pad(x, n).astype(np.float64) @ pad(x.T, n).astype(np.float64)
        np.testing.assert_allclose(c[:4, :4], (x.astype(np.float32).astype(np.float64)) @ (x.T.astype(np.float32).astype(np.float64)))
        self.assertEqual(np.count_nonzero(c[4:, :]), 0)
        with self.assertRaises(ValueError):
            pad(np.ones((9, 2)), n)

    def test_subset_picks_most_rated(self):
        items, users = size_subset(self.ratings, 2)
        np.testing.assert_array_equal(items, [0, 1])   # movies 0 and 1 have 2 ratings each
        np.testing.assert_array_equal(users, [0, 2])   # user 2 is most active, then user 0 (stable tie)

    def test_top_k_excludes_seen_and_breaks_ties_by_index(self):
        scores = np.array([[0.9, 0.5, 0.5, 0.1]])
        np.testing.assert_array_equal(top_k(scores, np.array([[True, False, False, False]]), 2), [[1, 2]])

    def test_overlap_and_precision(self):
        a, b = np.array([[1, 2], [3, 4]]), np.array([[2, 1], [3, 5]])
        self.assertAlmostEqual(overlap(a, b), 0.75)
        test = np.array([[0, 1, 5], [0, 9, 4], [1, 7, 2]])  # user 1 has no liked test item
        self.assertAlmostEqual(precision_at_k(a, test, 2), 0.5)


if __name__ == "__main__":
    unittest.main()
