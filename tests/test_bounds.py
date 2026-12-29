"""Exhaustive short-sequence checks for contrast bounds and strict decisions."""

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from bridge import certify
from evaluate import selftest


class ScoreChecks(unittest.TestCase):
    def test_response_controls(self):
        selftest()

    def test_bound_and_ceiling(self):
        rng = np.random.default_rng(9748)
        alphabet, n = 3, 4
        strings = np.array(list(itertools.product(range(alphabet), repeat=n)))
        for _ in range(24):
            owner = rng.integers(alphabet, size=(6, n))
            peers = rng.integers(alphabet, size=(8, 6, n))
            updates = rng.integers(alphabet, size=(4, 6, n))
            margin, simple, low, high = certify(owner, updates, peers, alphabet)
            dist = (strings[:, None] != owner).sum(-1)
            vote = (strings[:, None, None] == peers).sum(-1).mean(1)
            scores = n - dist - vote
            separations = []
            for g, target in enumerate(owner):
                radius = max(np.count_nonzero(x != target) for x in updates[:, g])
                delta = min(np.count_nonzero(x != target) for x in peers.reshape(-1, n))
                separations.append(delta - radius)
                good = scores[dist[:, g] <= radius, g]
                bad = scores[dist[:, g] >= delta, g]
                self.assertGreaterEqual(good.min(), low)
                self.assertLessEqual(bad.max(), high)
                attained = scores[dist[:, g] == 0, g].item()
                self.assertEqual(scores[:, g].max(), attained)
            self.assertEqual(margin, min(separations))
            self.assertGreaterEqual(low - high, simple)

    def test_constant_response_has_zero_strict_acceptance(self):
        owner = np.zeros((6, 16), dtype=int)
        updates = np.zeros((4, 6, 16), dtype=int)
        peers = np.zeros((8, 6, 16), dtype=int)
        margin, _, low, high = certify(owner, updates, peers, 3)
        self.assertEqual((margin, low, high), (0, 0, 0))
        self.assertFalse(low > high)


if __name__ == "__main__":
    unittest.main()
