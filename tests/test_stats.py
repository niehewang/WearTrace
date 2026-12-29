"""Synthetic-only checks. Run with python tests/test_stats.py or unittest."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import json
import tempfile
import unittest

import numpy as np
import pandas as pd

import stats


def synthetic():
    """Known paired negatives, strict thresholds, partial ties and unequal n."""
    negatives = np.array([[0.50, 0.40, 0.70, 0.10], [0.55, 0.30, 0.50, 0.60]])
    threshold = 0.5

    def auc(x, reference):
        return np.mean((x > reference).astype(float) + 0.5 * (x == reference))

    rows = []
    for di, ds in enumerate(["A", "B", "C", "D"]):
        for ai, arch in enumerate(["cnn", "res"]):
            for owner in range(2 + ai + di):
                methods = {
                    "optimal_diff": [0.5],
                    "paired_copy": [0.5],
                    "random": [0.36, 0.46, 0.56],
                }
                for method, seeds in methods.items():
                    for seed, start in enumerate(seeds):
                        for ci, child in enumerate(stats.CHILD):
                            s = start + 0.04 * (di + ci + owner)
                            positive = [s, s + 0.1]
                            for f in [0, 1]:
                                rows.append(
                                    dict(
                                        dataset=ds,
                                        arch=arch,
                                        owner=f"{owner:03d}",
                                        method=method,
                                        k=4,
                                        seed=seed,
                                        scenario="nominal",
                                        child=child,
                                        firm=f"f{f}",
                                        auc=auc(positive[f], negatives[f]),
                                        tpr=int(positive[f] > threshold),
                                        fpr=(negatives[f] > threshold).mean(),
                                        fa_any=(negatives.max(axis=0) > threshold).mean(),
                                        worst_auc=auc(min(positive), negatives.max(axis=0)),
                                        margin=start,
                                        unique=4,
                                        threshold=threshold,
                                    )
                                )
    return pd.DataFrame(rows)


class StatsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = synthetic()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "stats"
        self.csv = Path(tmp.name) / "toy.csv"

    def analyze(self, data, **kwargs):
        data.to_csv(self.csv, index=False)
        return stats.run(self.csv, self.dest, draws=600, **kwargs)

    def test_clustering_half_ties_and_strict_threshold(self):
        sample = self.df.iloc[0]
        self.assertEqual((sample.auc, sample.tpr, sample.worst_auc), (0.625, 0, 0.25))
        result = self.analyze(self.df)
        own, effects = result["owners"], result["effects"]
        self.assertEqual(len(own), 32 * 3)
        np.testing.assert_allclose(own["fpr"], 0.375)
        np.testing.assert_allclose(own["fa_any"], 0.75)
        self.assertEqual(own.owner.min(), "000")
        self.assertEqual(len(effects), (8 + 4 + 1) * 2 * 5)
        self.assertEqual(len(result["omit_dataset"]), 4 * 2)
        copy = effects[effects.comparator == "paired_copy"]
        np.testing.assert_allclose(copy[["delta", "lo95", "hi95"]], 0)
        family = effects[(effects.level == "overall") & (effects.metric == "worst_auc")]
        self.assertEqual(effects.family_lo.count(), 4)
        self.assertTrue((family.family_lo <= family.delta).all())
        self.assertTrue((family.family_hi >= family.delta).all())
        self.assertGreater(family.family_hi.min(), 0.0)
        np.testing.assert_allclose(
            family.family_hi - family.family_lo, (family.family_hi - family.family_lo).iloc[0]
        )
        audit = json.loads((self.dest / "audit.json").read_text(encoding="utf-8"))
        self.assertEqual(
            audit["seeds_per_method"], {"random": 3, "optimal_diff": 1, "paired_copy": 1}
        )
        self.assertEqual(audit["bootstrap"]["draws"], 600)

    def test_equal_cells_and_fixed_seed_reproducibility(self):
        tab = self.analyze(self.df)
        means = tab["means"]
        overall = means[(means.level == "overall") & (means.method == "random")].iloc[0]
        random = self.df.loc[self.df.method == "random"]
        by_cell = random.groupby(["dataset", "arch"]).worst_auc.mean()
        self.assertAlmostEqual(overall.worst_auc, by_cell.mean())
        self.assertNotAlmostEqual(overall.worst_auc, random.worst_auc.mean())
        self.assertEqual(overall.n_owner_fits, 32)
        extra = self.df.iloc[:3].assign(scenario="other", k=8)
        shuffled = pd.concat([self.df, extra]).sample(frac=1, random_state=17)
        alt = self.analyze(shuffled)
        for name in ("means", "owners", "effects", "omit_dataset"):
            pd.testing.assert_frame_equal(tab[name], alt[name])
        self.assertIn("other", alt["conditions"].scenario.values)

    def test_identical_selector_repetitions_do_not_shrink_intervals(self):
        original = self.analyze(self.df)
        dup = self.df[self.df.method == "optimal_diff"]
        more = pd.concat([self.df, dup.assign(seed=1), dup.assign(seed=2)])
        replicated = self.analyze(more)
        pd.testing.assert_frame_equal(
            original["effects"], replicated["effects"], atol=1e-13, rtol=1e-13
        )

    def test_periodic_margin_is_not_applicable(self):
        periodic = self.df[self.df.method == "paired_copy"].assign(
            method="period", margin=np.nan
        )
        result = self.analyze(pd.concat([self.df, periodic]))
        self.assertTrue(result["owners"].query("method == 'period'").margin.isna().all())
        with self.assertRaisesRegex(ValueError, "non-finite margin"):
            self.analyze(self.df.assign(margin=np.nan))

    def test_known_bootstrap_law(self):
        # Two owners per stratum. Paired effects are -1/2 and +1/2.
        # The overall bootstrap effect is Binomial(16, 1/2)/16 - 1/2.
        rows = []
        for ds in "ABCD":
            for arch in stats.ARCH:
                for owner in (0, 1):
                    for method, value in [("main", float(owner)), ("control", 0.5)]:
                        rows.append(
                            dict(
                                dataset=ds,
                                arch=arch,
                                owner=owner,
                                method=method,
                                **{name: value for name in stats.METRICS},
                            )
                        )
        _, result, _ = stats.contrasts(pd.DataFrame(rows), ["main", "control"], 20000, 10)
        overall = result.query("level == 'overall' and metric == 'auc'").iloc[0]
        self.assertEqual((overall.delta, overall.lo95, overall.hi95), (0.0, -0.25, 0.25))
        self.assertEqual((overall.family_lo, overall.family_hi), (-0.25, 0.25))

    def test_failures(self):
        bad = self.df.copy()
        for col, value, msg in [
            ("tpr", 0.5, "binary"),
            ("auc", 1.2, "outside"),
            ("owner", "", "empty owner"),
            ("tpr", 1, "incompatible"),
            ("fpr", 0.30, "repeated fpr"),
            ("threshold", 0.51, "repeated threshold"),
            ("worst_auc", 0.0, "repeated worst_auc"),
            ("fa_any", 0.80, "repeated fa_any"),
            ("margin", np.inf, "non-finite"),
            ("k", 1.5, "positive integer"),
        ]:
            with self.subTest(col=col, value=value):
                bad = self.df.copy()
                if col in ("k", "tpr"):
                    bad[col] = bad[col].astype(float)
                bad.at[0, col] = value
                with self.assertRaisesRegex(ValueError, msg):
                    self.analyze(bad)
        unpaired = self.df[(self.df.method != "random") | (self.df.owner != "000")]
        for frame, message in [
            (self.df.iloc[1:], "incomplete"),
            (pd.concat([self.df, self.df.iloc[:1]]), "duplicate"),
            (self.df.drop(columns=["tpr"]), "missing columns"),
            (self.df[self.df.dataset != "A"], "four nominal"),
            (self.df[self.df.arch != "res"], "both cnn"),
            (unpaired, "paired"),
            (self.df[self.df.seed != 2], "three seeds"),
            (self.df.assign(worst_auc=1.0), "exceeds"),
            (self.df.assign(fa_any=0.9), "union"),
            (self.df.assign(fa_any=0.3), "union"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.analyze(frame)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
