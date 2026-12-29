"""Synthetic unit tests only. Run with python -B tests/test_baselines.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import unittest
from collections import Counter
import math
import numpy as np

from baselines import NAMES, score, select


def entropy(symbols):
    return -sum(
        (n / len(symbols)) * math.log2(n / len(symbols)) for n in Counter(symbols).values()
    )


def oracle_fbi(x, z):
    hx, hz = entropy(x), entropy(z)
    return (hx + hz - entropy(list(zip(x, z)))) / min(hx, hz) if hx and hz else 0


class ComparatorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(494)
        self.y, self.ref = self.rng.integers(0, 4, size=(2, 13, 7), dtype=np.int16)
        self.peer = self.rng.integers(0, 4, size=(9, 13, 7), dtype=np.int16)

    def test_distinct_prefix_and_determinism(self):
        for method in (*NAMES, "fbi_all"):
            with self.subTest(method=method):
                large = select(method, self.y, self.ref, self.peer, 13, 9)
                small = select(method, self.y, self.ref, self.peer, 6, 9)
                np.testing.assert_array_equal(np.sort(large), np.arange(13))
                np.testing.assert_array_equal(small, large[:6])
                self.assertEqual(large.dtype, np.dtype("int64"))
                self.assertEqual(score(method, self.y, self.ref, self.peer).shape, (9,))
                self.assertEqual(score(method, self.y, self.ref, self.peer[:0]).shape, (0,))

    def test_akh_negative_selection_and_native_mask(self):
        y = np.zeros((4, 3), dtype=int)
        ref = y.copy()
        ref[2, 1] = ref[3, 2] = 1
        self.assertEqual(set(select("AKH", y, ref, None, 2, 123)), {2, 3})
        obs = np.stack([y, ref])
        np.testing.assert_array_equal(score("akh", y, ref, obs), [0, 1])
        np.testing.assert_array_equal(score("akh", y, y, obs), [0, 0])
        np.testing.assert_array_equal(score("akh", y, y, obs, selection_ref=ref), [1, 0])

    def test_balanced_and_nmi(self):
        y = np.zeros((3, 4), dtype=int)
        ref = np.array([[0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(select("FBI", y, ref, None, 1, 44)[0], 1)
        obs = np.stack([ref, 1 - ref, y, ref * 3])
        np.testing.assert_allclose(score("fbi", y, ref, obs), [1, 1, 0, 1])
        np.testing.assert_allclose(score("fbi", y, y, obs), [0, 0, 0, 0])
        xx = (self.ref == self.y).ravel().tolist()
        zz = [(p == self.y).ravel().tolist() for p in self.peer]
        np.testing.assert_allclose(
            score("fbi_all", self.y, self.ref, self.peer),
            [oracle_fbi(xx, z) for z in zz],
            atol=1e-13,
        )

    def test_sac_matches_direct_gram(self):
        ref = self.ref.astype(np.int64) * 10**10 - 8000
        obs = np.concatenate([self.peer.astype(np.int64), ref[None], -ref[None]])[:, :, ::-1]
        x = ref[:, ::-1].ravel()
        gx = np.equal.outer(x, x)
        expected = [np.mean(gx == np.equal.outer(z.ravel(), z.ravel())) for z in obs]
        actual = score("SAC-normal", self.y, ref[:, ::-1], obs)
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(actual[-2:], [1, 1])
        constant = np.zeros((4, 2), dtype=int)
        self.assertEqual(score("sac", constant, constant, constant[None]).item(), 1)

    def test_it_matches_exhaustive_joint_entropy(self):
        # Repeated signatures and ties, including the regime after saturation.
        bank = self.rng.integers(0, 2, size=(21, 12, 2), dtype=np.int16)
        y = bank[0]
        selected = select("Informative Triggers", y, y, bank[1:], 12, 2)
        prefix = []
        for idx in selected:
            scores = {
                i: entropy([tuple(row) for row in bank[:, prefix + [i]].reshape(len(bank), -1)])
                for i in range(12)
                if i not in prefix
            }
            self.assertAlmostEqual(scores[idx], max(scores.values()), places=12)
            prefix.append(idx)

    def test_greedy_elimination_and_mean_differ(self):
        ref = np.zeros((4, 5), dtype=int)
        z = np.zeros((3, 4, 5), dtype=int)
        z[:2, 0, 0] = 1  # most peers eliminated
        z[0, 1, :] = 1  # biggest mean disagreement
        z[2, 2, :2] = 1  # separates last peer
        z[0, 3, 1] = 1
        self.assertEqual(select("mean", ref, ref, z, 1, 34)[0], 1)
        np.testing.assert_array_equal(select("fbi_greedy", ref, ref, z, 2, 34), [0, 2])
        np.testing.assert_allclose(score("mean", ref, ref, z), [13 / 20, 19 / 20, 18 / 20])

    def test_identical_peers_and_no_errors(self):
        peers = np.stack([self.ref] * 3)
        expected = select("random", self.ref, self.ref, peers, 4, 24)
        for method in (*NAMES, "fbi_all"):
            np.testing.assert_array_equal(
                select(method, self.ref, self.ref, peers, 4, 24), expected
            )

    def test_noncontiguous_large_batch(self):
        obs = np.broadcast_to(self.ref, (3300, *self.ref.shape))
        for method in NAMES:
            actual = score(method, self.y, self.ref, obs)
            np.testing.assert_allclose(actual, np.ones(len(obs)), atol=1e-13)

    def test_malformed_inputs(self):
        with self.assertRaises(ValueError):
            select("unknown", self.y, self.ref, self.peer, 2, 2)
        with self.assertRaises(ValueError):
            select("mean", self.y, self.ref, self.peer[:0], 4, 2)
        with self.assertRaises(ValueError):
            select("random", self.y, self.ref, self.peer, 14, 2)
        with self.assertRaises(ValueError):
            score("sac", self.y, self.ref, self.peer[:, :, :-1])
        with self.assertRaises(ValueError):
            score("fbi", self.y.astype(float), self.ref, self.peer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
