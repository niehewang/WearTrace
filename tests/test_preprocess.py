"""Check boundaries and timestamps in synthetic and prepared data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from io import BytesIO
import json
import unittest
from zipfile import ZipFile

import numpy as np

import preprocess as pp


class BoundaryChecks(unittest.TestCase):
    def test_unlabeled_holes_and_label_change(self):
        ix, starts, causes = pp.partition(np.array([-1, 0, 0, -1, 0, 1, 1, -1]))
        np.testing.assert_array_equal(ix, [1, 2, 4, 5, 6])
        np.testing.assert_array_equal(starts, [0, 2, 3])
        self.assertEqual(causes, ["source_start", "excluded_run", "activity_change"])

    def test_clock_edges(self):
        tt = np.array([0, 250000000, 500000001, 500000001, 101, 102], dtype=np.int64)
        _, starts, reasons = pp.partition(np.zeros(6, dtype=int), tt)
        self.assertEqual(starts.tolist(), [0, 2, 3, 4])
        self.assertEqual(reasons[1:], ["step_gt_250ms", "nonpositive_step", "nonpositive_step"])

    def test_hapt_boundaries(self):
        intervals = [[1, 1, 1], [2, 2, 3], [7, 4, 5], [6, 7, 8]]
        self.assertEqual(pp.hapt_labels(8, intervals).tolist(), [0, 1, 1, -1, -1, -1, 5, 5])
        for bad in ([[1, 1, 4], [2, 4, 6]], [[1, 0, 1]], [[1, 1, 9]], [[13, 1, 8]]):
            with self.assertRaises(ValueError):
                pp.hapt_labels(8, bad)

    def test_mhealth_axis_order(self):
        buf = BytesIO()
        data = np.array([list(range(1, 24)) + [code] for code in [1, 0, 1, 2]])
        with ZipFile(buf, "w") as z:
            raw = BytesIO()
            np.savetxt(raw, data, fmt="%d")
            z.writestr("MHEALTHDATASET/mHealth_subject1.log", raw.getvalue())
        out = pp.Traces(319)
        out.people, out.classes = [1], [1, 2]
        with ZipFile(buf) as z:
            pp.mhealth(z, out)
        d, report = out.finish()
        np.testing.assert_array_equal(d["x"], [[15, 16, 17]] * 3)
        self.assertEqual(d["seq"].tolist(), [0, 1, 2])
        self.assertEqual(report["excluded"], 1)
        self.assertEqual(d["y"].tolist(), [0, 0, 1])

    def test_dsads_axes_and_file_order(self):
        buf = BytesIO()
        with ZipFile(buf, "w") as z:
            for i in range(60, 0, -1):
                text = (",".join(str(i * 100 + j) for j in range(1, 46)) + "\n") * 125
                z.writestr(f"data/a01/p1/s{i:02}.txt", text)
        out = pp.Traces(256)
        out.people, out.classes = [1], [1]
        with ZipFile(buf) as z:
            pp.dsads(z, out)
        d, _ = out.finish()
        self.assertEqual(d["x"].shape, (7500, 3))
        self.assertEqual(
            d["x"][[0, 125, -1]].tolist(),
            [[110, 111, 112], [210, 211, 212], [6010, 6011, 6012]],
        )
        self.assertFalse(d["seq"].any())

    def test_watch_parser(self):
        raw = b"1607,M,9007199254740993,2,3,4;\n1607,O,9007199254740994,-1,0,3;\n"
        x, y, ts = pp.watch_rows(raw, 1607)
        self.assertEqual(ts.tolist(), [9007199254740993, 9007199254740994])
        self.assertEqual(x[-1].tolist(), [-1, 0, 3])
        self.assertEqual(y.tolist(), [12, 13])
        with self.assertRaises(ValueError):
            pp.watch_rows(raw, 1608)
        with self.assertRaises(ValueError):
            pp.watch_rows(raw.replace(b",M,", b",N,"), 1607)

    def test_no_nan_or_wrong_subject(self):
        out = pp.Traces(319)
        for who, value in [(0, 1), (1, np.nan), (1, np.inf)]:
            with self.assertRaises(ValueError):
                out.add(who, "sample", np.full((2, 3), value), np.zeros(2, dtype=int))

    def test_resample_with_labels_and_clock_resets(self):
        out = pp.Traces(507, resample=True)
        out.people, out.classes = [1600], ["A", "B"]
        ts = 2**54 + np.array([0, 100, 125, 196, 447, 447, 445], dtype=np.int64) * 1_000_000
        x = np.repeat(np.array([0, 2, 100, 171, 200, 300, 400])[:, None], 3, axis=1)
        out.add(1600, "watch", x, [0, 0, 1, 1, 1, 1, 1], ts)
        d, report = out.finish()
        self.assertEqual(d["x"][:, 0].tolist(), [0, 1, 2, 100, 150, 200, 300, 400])
        self.assertEqual(d["seq"].tolist(), [0, 0, 0, 1, 1, 2, 3, 4])
        self.assertEqual(d["y"].tolist(), [0, 0, 0, 1, 1, 1, 1, 1])
        self.assertEqual(report["sequence_records"][1][-1], 2**54 + 175_000_000)
        with self.assertRaises(ValueError):
            pp.interpolate_watch(x, ts)

    def test_source_boundaries_preserve_same_label(self):
        out = pp.Traces(341)
        out.people, out.classes = [1, 2], [1]
        for who in [1, 1, 2]:
            out.add(who, "sample", np.ones((2, 3)), [0, 0])
        d, _ = out.finish()
        self.assertEqual(d["sub"].tolist(), [1, 1, 1, 1, 2, 2])
        self.assertEqual(d["seq"].tolist(), [0, 0, 1, 1, 2, 2])


class SavedChecks(unittest.TestCase):
    folder = None

    def test_summaries_and_boundaries(self):
        if self.folder is None:
            self.skipTest("use --processed PATH for the local archives")
        for stem in ("319", "341", "256", "507"):
            with self.subTest(stem=stem):
                path = self.folder / f"{stem}.npz"
                meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
                self.assertEqual(pp.digest(path), meta["npz_sha256"])
                with np.load(path, allow_pickle=False) as z:
                    self.assertEqual(set(z.files), {"x", "y", "sub", "seq", "hz"})
                    x, y, sub, seq, hz = (z[k] for k in ("x", "y", "sub", "seq", "hz"))
                self.assertEqual(hz.shape, ())
                self.assertEqual(int(hz), meta["hz"])
                self.assertEqual(x.shape, (meta["kept"], 3))
                self.assertTrue(np.isfinite(x).all())
                self.assertEqual(
                    (x.dtype, y.dtype, sub.dtype, seq.dtype),
                    (np.float32, np.int16, np.int16, np.int32),
                )
                self.assertEqual(np.unique(sub).tolist(), meta["subject_ids"])
                self.assertEqual(np.bincount(y).tolist(), meta["samples_by_y"])
                self.assertEqual(len(np.unique(y)), meta["classes"])
                records = meta["sequence_records"]
                self.assertEqual(len(records), meta["sequences"])
                self.assertEqual(sum(meta["sequence_starts"].values()), len(records))
                self.assertEqual(np.bincount(seq).tolist(), [a[3] for a in records])
                row = 0
                for i, (src, raw, k, n, label, reason, *extra) in enumerate(records):
                    self.assertEqual(k, row)
                    self.assertGreater(n, 0)
                    self.assertTrue((seq[k : k + n] == i).all())
                    self.assertTrue((y[k : k + n] == label).all())
                    self.assertTrue((sub[k : k + n] == meta["sources"][src]["subject"]).all())
                    if stem == "507":
                        lo, hi, raw_n, end = extra
                        self.assertEqual(end, lo + (n - 1) * 50_000_000)
                        self.assertLessEqual(end, hi)
                        self.assertLess(hi - end, 50_000_000)
                    else:
                        raw_n = n
                    self.assertLessEqual(raw + raw_n, meta["sources"][src]["rows"])
                    row += n
                self.assertEqual(row, len(x))


if __name__ == "__main__":
    if "--processed" in sys.argv:
        i = sys.argv.index("--processed")
        SavedChecks.folder = Path(sys.argv[i + 1])
        del sys.argv[i : i + 2]
    else:
        del SavedChecks
    unittest.main()
