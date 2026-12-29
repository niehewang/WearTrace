"""Synthetic CPU replay, consistency and timing checks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import edge
import margin
import models
import contrast
import json
import tempfile
import unittest
import numpy as np
import torch

edge.configure()


def synthetic(root, arch="cnn", child="orig", hz=25):
    rng = np.random.default_rng(292)
    c, k = 5, 6
    torch.manual_seed(137)
    model = models.net("sep" if child == "distill" else arch, c).eval()
    owner = arch + "_owner0_orig"
    tag = arch + "_owner0_" + child
    state = root / (tag + ".pt")
    torch.save(model.state_dict(), state)
    rows = []
    for i, (role, variation) in enumerate(
        [
            ("owner", "orig"),
            ("owner", "p20"),
            ("owner", "p35"),
            ("owner", "q5"),
            ("owner", "short"),
            ("owner", "distill"),
            ("peer", "orig"),
            ("peer", "orig"),
        ]
    ):
        j = i - 6 if role == "peer" else 0
        rows.append(
            dict(
                tag=f"{arch}_{role}{j}_{variation}",
                role=role,
                i=j,
                arch=arch,
                child=variation,
                sha=edge.sha(state),
                params=sum(v.numel() for v in model.parameters()),
            )
        )
    labels = rng.integers(0, c, size=(len(rows), k, 2, 20), dtype=np.int8)
    replay = rng.normal(0, 1, (k, 3, 10 * hz)).astype("float32")
    mean, std = np.asarray([0.1, 0.2, -0.5], "f"), np.asarray([1.1, 0.9, 1.8], "f")
    meta = dict(pool_n=k, c=c, hz=hz, mean=mean.tolist(), std=std.tolist())
    (root / "meta.json").write_text(json.dumps(meta))
    (root / "models.json").write_text(json.dumps(rows))
    np.savez(root / "replay.npz", replay=replay, pool=np.arange(k) * 200)
    z = torch.from_numpy((replay - mean[None, :, None]) / std[None, :, None])
    labels[[r["tag"] for r in rows].index(tag)] = models.infer(model, models.windows(z, hz))
    np.savez(root / "labels.npz", raw=labels)
    (root / "complete.json").write_text(
        json.dumps({k: edge.sha(root / k) for k in edge.SOURCE})
    )
    return edge.parser().parse_args(
        [
            str(root),
            "--tag",
            tag,
            "--weights",
            str(state),
            "--owner",
            owner,
            "--indices",
            "5,0,2",
            "--rounds",
            "2",
            "--warm",
            "3",
            "--groups",
            "2",
            "--group-size",
            "2",
            "--output",
            str(root / "bench"),
        ]
    )


class EdgeTests(unittest.TestCase):
    def test_votes_and_ties(self):
        vote = edge.Vote(5)
        self.assertEqual([vote.push(x) for x in [1, 2, 1, 2, 4]], [None] * 4 + [2])
        vote = edge.Vote(3)
        self.assertEqual([vote.push(x) for x in [1, 2, 4, 5, 6]], [None] * 4 + [6])
        rng = np.random.default_rng(301)
        raw = rng.integers(0, 6, (4, 13, 2, 20), dtype=np.int8)
        actual = np.stack([edge.publish(v) for v in raw])
        np.testing.assert_array_equal(actual, margin.publish(raw))
        np.testing.assert_array_equal(edge.reference(raw), actual)
        np.testing.assert_array_equal(actual[:, 0], raw[:, :, 0, 4:])

    def test_natural_window_indices(self):
        class Position:
            def __call__(self, z):
                # Exactly one output class indicates the first sample, another
                # assertion ensures the final sample falls within the same window.
                start = int(z[0, 0, 0])
                self_end = int(z[0, 0, -1])
                if self_end != start + z.shape[-1] - 1:
                    raise ValueError("window endpoint")
                return torch.nn.functional.one_hot(torch.tensor([start % 31]), 31)

        for hz in (20, 25, 50):
            series = np.arange(3 * hz * 10, dtype="f").reshape(1, 3, -1)
            norm = dict(mean=[0] * 3, std=[1] * 3)
            raw, _ = edge.timed_windows({"identity": Position()}, series, norm, hz, 1, 1)
            view = models.windows(torch.from_numpy(series), hz)
            np.testing.assert_array_equal(raw["identity"][0], view[..., 0, 0].numpy() % 31)

    def test_selection_and_scope(self):
        for bad in ("-1", "2,2", "[false]", "[1.5]", "[]"):
            with self.assertRaises(ValueError):
                edge.parse_indices(bad)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = synthetic(root)
            args.indices = "6"
            with self.assertRaisesRegex(ValueError, "pool size/index"):
                edge.run(args)
            args.indices = "3,1"
            args.weights.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "weight hash"):
                edge.run(args)
            (root / "meta.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "input hash"):
                edge.run(args)

    def test_system_including_serialized_model(self):
        for arch, child, hz in (
            ("cnn", "orig", 25),
            ("res", "orig", 50),
            ("res", "distill", 20),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                args = synthetic(Path(tmp), arch, child, hz)
                report = edge.run(args)
                self.assertEqual(report["status"], "EXACT")
                self.assertEqual(report["arch"], "sep" if child == "distill" else arch)
                self.assertEqual(report["window"]["script"]["n"], 2 * 3 * 2 * 20)
                self.assertEqual(report["raw_first_pass_count"], 3 * 2 * 20)
                self.assertEqual(report["published_first_pass_count"], 3 * 6 * 16)
                self.assertEqual(report["cost"]["public_int8_bytes"], 3 * 16)
                self.assertEqual(report["cost"]["raw_accel_float32_bytes"], 3 * 10 * hz * 12)
                self.assertEqual(
                    report["cost"]["contrast_diff_template_bytes"], 3 * 16 * 6 * 5 * 2
                )
                self.assertEqual(
                    report["cost"]["margin_global_template_bytes"], 3 * 16 * 6 + 24
                )
                self.assertEqual(report["selected"], [5, 0, 2])
                self.assertEqual(report["runtime"]["threads"], 1)
                with (args.output / "network.ts").open("rb") as src:
                    m = torch.jit.load(src, map_location="cpu")
                self.assertEqual(tuple(m(torch.ones(1, 3, 2 * hz)).shape), (1, 5))
                with np.load(args.output / "observations.npz", allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["reference_raw"], z["script_raw"][0])
                    np.testing.assert_array_equal(
                        z["reference_published"], z["eager_published"][-1]
                    )
                with self.assertRaisesRegex(ValueError, "empty output"):
                    edge.run(args)

    def test_can_detect_bad_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = synthetic(root)
            with np.load(root / "labels.npz") as f:
                raw = f["raw"]
            raw[0, 5, 0, 10] = (raw[0, 5, 0, 10] + 1) % 5
            np.savez(root / "labels.npz", raw=raw)
            (root / "complete.json").write_text(
                json.dumps({k: edge.sha(root / k) for k in edge.SOURCE})
            )
            report = edge.run(args)
            self.assertEqual(report["status"], "DECISION_MISMATCH")
            self.assertEqual(report["comparisons"]["eager"]["all_pass_raw_vs_reference"], 2)
            self.assertGreaterEqual(
                report["comparisons"]["script"]["all_pass_public_vs_reference"], 2
            )

    def test_scoring(self):
        rng = np.random.default_rng(808)
        pub = margin.publish(rng.integers(0, 4, (10, 8, 2, 20), dtype=np.int8))
        target, shadows, peers = pub[0], pub[1:5], pub[5:8]
        table = edge.contrast_table(target, peers, 4)
        radius = edge.margin_radius(target, shadows)
        _, rad = margin.build(target, shadows, peers)
        expected = margin.ours(pub, target, np.arange(8), rad)
        expected_c = contrast.contrast_score(pub, target, peers, np.arange(8))
        for i, obs in enumerate(pub):
            for g, row in enumerate(obs):
                self.assertEqual(edge.margin_scores(row, target, radius).max(), expected[i, g])
                self.assertEqual(edge.match(row, table).max(), expected_c[i, g])
                np.testing.assert_array_equal(
                    edge.match(row, table), edge.direct_scores(row, target, peers)
                )
        # Maximizing per individual clip would give 2 rather than 1.
        target = np.zeros((6, 2, 16), dtype=np.int8)
        shadows = np.zeros((2, 6, 2, 16), dtype=np.int8)
        shadows[0, :, 0, 0] = shadows[1, :, 1, 0] = 1
        np.testing.assert_array_equal(edge.margin_radius(target, shadows), np.ones(6))

    @unittest.skipUnless(
        edge.shutil.which("cl.exe") or edge.shutil.which("g++") or edge.shutil.which("clang++"),
        "C++ compiler not available",
    )
    def test_cpp(self):
        rng = np.random.default_rng(137)
        with edge.compiled() as (lib, detail):
            self.assertGreater(detail["dll_bytes"], 0)
            for classes in (2, 6, 19):
                raw = rng.integers(0, classes, (12, 5, 2, 20), dtype=np.int8)
                pub = margin.publish(raw)
                target = np.ascontiguousarray(pub[0])
                table = edge.contrast_table(target, pub[1:5], classes)
                radius = edge.margin_radius(target, pub[5:9])
                for i in range(len(raw)):
                    for g, (p, w) in enumerate(edge.FIRMWARES):
                        row = np.ascontiguousarray(pub[i, g])
                        for j in range(len(row)):
                            fn, dest = edge.cpp_vote(lib, raw[i, j, p], w)
                            fn()
                            np.testing.assert_array_equal(dest, row[j])
                        fn, dest = edge.cpp_match(lib, row, table)
                        self.assertEqual(fn(), edge.direct_scores(row, target, pub[1:5]).max())
                        np.testing.assert_array_equal(
                            dest, edge.direct_scores(row, target, pub[1:5])
                        )
                        fn, dest = edge.cpp_margin(lib, row, target, radius)
                        self.assertEqual(fn(), edge.margin_scores(row, target, radius).max())
                        np.testing.assert_array_equal(
                            dest, edge.margin_scores(row, target, radius)
                        )
                with self.assertRaises(ValueError):
                    edge.cpp_match(lib, np.full_like(row, classes), table)
                with self.assertRaises(ValueError):
                    edge.cpp_vote(lib, raw[0, 0, 0], 6)
        with tempfile.TemporaryDirectory() as tmp:
            args = synthetic(Path(tmp))
            args.cpp = True
            report = edge.run(args)
            self.assertEqual(report["status"], "EXACT")
            self.assertIn("cpp_margin_global", report["operations"])
            self.assertIn("cpp_contrast_diff", report["operations"])


if __name__ == "__main__":
    unittest.main()
