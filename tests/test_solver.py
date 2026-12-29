"""No experiment inputs. Run python -B tests/test_solver.py [--bench]."""

import os
import sys
import time
import unittest
from pathlib import Path
from itertools import combinations

if __name__ == "__main__":
    # These controls affect this test process only, and precede NumPy import.
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[variable] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
try:
    from solver import solve, _improve, _pairs
    from margin import choose, build
finally:
    sys.path.pop(0)


def exhaustive(a, k):
    return max(a[:, subset].sum(axis=1).min() for subset in combinations(range(a.shape[1]), k))


def check_integer(a, k, item):
    """Independent exact verification for signed integer count matrices."""
    sel, w = item["sel"], item["weights"]
    assert sel.dtype == np.int64 and sel.shape == (k,)
    assert np.unique(sel).size == k and sel.min() >= 0 and sel.max() < a.shape[1]
    assert w.shape == (a.shape[0],) and w.min() >= 0 and np.isfinite(w).all()
    q = 2**32
    numer = np.rint(w * q).astype(np.int64)
    assert np.array_equal(w * q, numer) and numer.sum() == q
    assert int(np.max(np.abs(a))) * q * k <= 2**53
    # This check uses integer arithmetic, unlike the optimization code.
    weighted = np.einsum("i,ij->j", numer, a, dtype=np.int64, optimize=False)
    expected = int(np.sort(weighted)[-k:].sum())
    assert item["upper"] * q == expected
    assert item["lower"] == a[:, sel].sum(axis=1).min()
    assert item["lower"] <= item["upper"]


class MaxMinTests(unittest.TestCase):
    def test_exhaustive_bound_and_greedy(self):
        rng = np.random.default_rng(1049)
        for index in range(24):
            a = rng.integers(-16, 17, (3 + index * 2, 8), dtype=np.int64)
            if index % 3 == 0:
                a = np.asfortranarray(a)
            if index % 3 == 1:
                a = a[:, ::-1]
            frozen = a.copy()
            oracle = choose(a, 8)
            for k, item in solve(a, [1, 2, 3, 4, 6, 8]).items():
                check_integer(a, k, item)
                optimum = exhaustive(a, k)
                self.assertLessEqual(item["lower"], optimum)
                self.assertGreaterEqual(item["upper"], optimum)
                self.assertGreaterEqual(item["lower"], a[:, oracle[:k]].sum(axis=1).min())
                if k in (1, 8):
                    self.assertEqual(item["lower"], optimum)
            np.testing.assert_array_equal(a, frozen)

    def test_signed_build(self):
        rng = np.random.default_rng(71)
        # Fabricated label streams pass through the same build interface as the selector.
        target = rng.integers(0, 4, (3, 10, 16), dtype=np.int8)
        sh = rng.integers(0, 4, (2, 3, 10, 16), dtype=np.int8)
        peer = rng.integers(0, 4, (4, 3, 10, 16), dtype=np.int8)
        a, _ = build(target, sh, peer)
        self.assertLess(a.min(), 0)
        for k, item in solve(a, [1, 2, 4, 8]).items():
            check_integer(a, k, item)
            self.assertLessEqual(item["lower"], exhaustive(a, k))
            self.assertGreaterEqual(item["upper"], exhaustive(a, k))

    def test_all_negative_exact_cardinality(self):
        a = np.array([[-3, -7, -1, -5, -5]])
        for k, item in solve(a, [1, 2, 3, 5]).items():
            check_integer(a, k, item)
            self.assertEqual(item["lower"], exhaustive(a, k))
            self.assertEqual(item["upper"], item["lower"])

    def test_ties_and_identical_columns(self):
        a = np.zeros((23, 14), dtype=np.int16)
        for k, item in solve(a, [1, 4, 7]).items():
            check_integer(a, k, item)
            np.testing.assert_array_equal(item["sel"], np.arange(k))
            self.assertEqual(item["upper"], 0)

    def test_dual_may_be_strict(self):
        example = np.array([[1, 0], [0, 1]])
        result = solve(example, [1, 2])
        self.assertEqual(result[1]["lower"], 0)
        self.assertEqual(result[1]["upper"], 0.5)
        self.assertEqual(result[2]["lower"], result[2]["upper"])

    def test_nontrivial_integer_gap(self):
        # Retain a discovered counterexample to unqualified optimality.
        a = np.random.default_rng(28).integers(-16, 17, (20, 12), dtype=np.int64)
        item = solve(a, [6])[6]
        optimum = exhaustive(a, 6)
        self.assertEqual(optimum, -10)
        check_integer(a, 6, item)
        self.assertLessEqual(item["lower"], optimum)
        self.assertLessEqual(optimum, item["upper"])

    def test_pair_move_crosses_plateau(self):
        a = np.array([[3.0, 3.0, 9.0, 0.0], [3.0, 3.0, 0.0, 9.0]])
        greedy = choose(a, 2)
        np.testing.assert_array_equal(greedy, [0, 1])
        np.testing.assert_array_equal(_improve(a, a.T, greedy), greedy)
        np.testing.assert_array_equal(_pairs(a, a.T, greedy), [2, 3])
        item = solve(a, [2])[2]
        self.assertEqual((item["lower"], item["upper"]), (9.0, 9.0))

    def test_reproducible_budgets_and_order(self):
        rng = np.random.default_rng(702)
        a = rng.integers(-16, 17, (88, 100))
        first = solve(a, [1, 2, 4, 8, 12])
        second = solve(a, [np.int64(12), 4, 8, 4, 2, 1])
        for k in first:
            single = solve(a, [k])[k]
            for name, value in first[k].items():
                np.testing.assert_array_equal(value, second[k][name])
                np.testing.assert_array_equal(value, single[name])

    def test_fractional_bounds(self):
        rng = np.random.default_rng(911)
        a = rng.normal(size=(31, 8))
        for k, item in solve(a, [1, 3, 7]).items():
            val = exhaustive(a, k)
            self.assertLessEqual(item["lower"], val + 1e-12)
            self.assertGreaterEqual(item["upper"], val - 1e-12)
            self.assertAlmostEqual(
                item["upper"],
                np.sort((item["weights"][:, None] * a).sum(axis=0))[-k:].sum(),
                places=9,
            )

    def test_invalid_data(self):
        for bad in (np.zeros((0, 3)), np.array([1, 2]), [[1.0, np.nan]], [[-np.inf, 0.0]]):
            with self.assertRaises(ValueError):
                solve(bad, [1])
        for ks in ([True], [0], [4], [1.0], []):
            with self.assertRaises(ValueError):
                solve([[1.0, 2.0, 3.0]], ks)


def benchmark():
    """Three synthetic inputs. Timings exclude generation and verification."""
    import platform
    from threadpoolctl import threadpool_info, threadpool_limits

    with threadpool_limits(limits=1):
        print("Python", platform.python_version(), "NumPy", np.__version__, platform.platform())
        print("Thread pools", threadpool_info())
        assert all(info["num_threads"] == 1 for info in threadpool_info())
        rng = np.random.default_rng(92)
        n = 1248
        shape = (2000, n)
        ks = [1, 2, 4, 8, 12]
        for kind in ("signed", "structured", "constant"):
            if kind == "signed":
                a = rng.integers(-16, 17, shape, dtype=np.int32)
            elif kind == "structured":
                d = rng.integers(0, 17, (6, 14, 6, 1, n), dtype=np.int32)
                r = rng.integers(0, 17, (6, 1, 1, 4, n), dtype=np.int32)
                a = (d - r).reshape(-1, n)
            else:
                a = np.zeros(shape, dtype=np.int32)
            start = time.perf_counter()
            result = solve(a, ks)
            elapsed = time.perf_counter() - start
            greedy = choose(a, max(ks))
            print(kind, a.shape, "seconds", round(elapsed, 3))
            for k, item in result.items():
                check_integer(a, k, item)
                g = a[:, greedy[:k]].sum(axis=1).min()
                assert item["lower"] >= g
                print(f"  k={k:2d} greedy={g} lower={item['lower']} upper={item['upper']:.6f}")


if __name__ == "__main__":
    bench = "--bench" in sys.argv
    if bench:
        sys.argv.remove("--bench")
    tests = unittest.main(verbosity=2, exit=False)
    if not tests.result.wasSuccessful():
        sys.exit(1)
    if bench:
        benchmark()
