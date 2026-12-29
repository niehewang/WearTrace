"""Build label-pure, source-contiguous acceleration traces from four UCI archives.

python code/preprocess.py data processed
python code/preprocess.py data processed --resample  # additional WISDM 507r
The default preserves source units and sample order with no interpolation. The
optional WISDM variant samples at 20 Hz within each source segment. Neither path
performs windowing, filtering, feature extraction or split selection. Never cross seq IDs.
The JSON report maps each seq back to the source and records any dropped rows.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np


WISDM_CODES = "ABCDEFGHIJKLMOPQRS"
GAP_NS = 250_000_000  # five nominal watch sampling intervals
STEP_NS = 50_000_000
# name, sensor, nominal sampling Hz, expected people, class codes in y order
SOURCES = {
    319: ("MHEALTH", "right wrist/lower arm", 50, range(1, 11), range(1, 13)),
    341: ("HAPT", "waist phone", 50, range(1, 31), range(1, 7)),
    256: ("DSADS", "right arm", 25, range(1, 9), range(1, 20)),
    507: ("WISDM", "watch", 20, range(1600, 1651), WISDM_CODES),
}
NOTES = {
    319: "Each subject log, columns 15-17 in m/s^2. Drop null activity 0 in column 24.",
    341: (
        "RawData/acc only (g). Treat label start/end as 1-based inclusive sample "
        "positions. Keep activities 1-6. Discard gaps and 7-12 (transitions)."
    ),
    256: (
        "For each (activity,subject), concatenate s01..s60, 125 rows each. "
        "Columns 10-12. This uses the UCI segment order, not measured timestamps."
    ),
    507: (
        "Raw watch acceleration in file order. Break at activity changes, "
        "nonpositive timestamp steps or steps >250 ms. No timestamp resampling. "
        "Hz denotes the nominal playback rate, not measured elapsed time."
    ),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def partition(labels, timestamps=None, activity_first=False):
    """A negative label marks an excluded sample. Return kept indices and breaks.

    Boundary counts are exclusive. Prioritization affects reported reasons only.
    Never sort timestamps, even if the clock moves backwards.
    """
    ix = np.flatnonzero(labels >= 0)
    check(len(ix) > 0, "no labeled samples in source")
    cuts = {"excluded_run": np.diff(ix) != 1}
    if activity_first:
        cuts["activity_change"] = np.diff(labels[ix]) != 0
    if timestamps is not None:
        check(timestamps.shape == labels.shape, "timestamp count")
        dt = np.diff(timestamps[ix])
        cuts["nonpositive_step"] = dt <= 0
        cuts["step_gt_250ms"] = dt > GAP_NS
    if not activity_first:
        cuts["activity_change"] = np.diff(labels[ix]) != 0
    reasons = np.zeros(len(ix) - 1, dtype=np.int8)
    for n, cut in enumerate(cuts.values(), 1):
        reasons[(reasons == 0) & cut] = n
    before = np.flatnonzero(reasons)
    starts = np.r_[0, before + 1]
    keys = ["source_start"] + list(cuts)
    return ix, starts, ["source_start"] + [keys[k] for k in reasons[before]]


def interpolate_watch(x, ts):
    """Sample t0 + k*50 ms (k >= 0), stopping at or before the final raw point."""
    check(len(ts) == len(x) and len(ts) > 0, "empty or mismatched watch sequence")
    dt = np.diff(ts)
    check(np.all((dt > 0) & (dt <= GAP_NS)), "interpolation across a clock break")
    relative = ts - ts[0]  # center as int64 before float conversion in np.interp
    grid = np.arange(0, relative[-1] + 1, STEP_NS, dtype=np.int64)
    check(grid[-1] <= relative[-1] < grid[-1] + STEP_NS, "grid endpoint")
    axes = [np.interp(grid, relative, a, left=np.nan, right=np.nan) for a in x.T]
    result = np.column_stack(axes).astype(np.float32)
    check(np.isfinite(result).all(), "nonfinite resample")
    return result


class Traces:
    def __init__(self, uci, resample=False):
        self.uci = uci
        check(not resample or uci == 507, "resampling only applies to WISDM")
        self.resample = resample
        self.name, self.sensor, self.hz, self.people, self.classes = SOURCES[uci]
        self.batches = []
        self.rows = 0
        self.kept = 0
        self.members = []
        self.segments = []
        self.breaks = Counter()
        self.extra = {}

    def add(self, subject, source, x, labels, timestamps=None):
        labels = np.asarray(labels)
        x = np.asarray(x, dtype=np.float32)
        check(subject in self.people, f"subject {subject} in {source}")
        check(labels.ndim == 1 and x.shape == (len(labels), 3), f"shape in {source}")
        check(np.isfinite(x).all(), f"nonfinite acceleration in {source}")
        check(
            np.issubdtype(labels.dtype, np.integer)
            and labels.min() >= -1
            and labels.max() < len(self.classes),
            f"activity in {source}",
        )
        ix, starts, reasons = partition(labels, timestamps, activity_first=self.resample)
        lengths = np.diff(np.r_[starts, len(ix)])
        first = len(self.segments)
        ids = np.arange(first, first + len(starts), dtype=np.int32)
        produced = 0
        resampled = []
        for start, size, reason in zip(starts, lengths, reasons):
            row = int(ix[start])
            size = int(size)
            n_out = size
            if self.resample:
                check(timestamps is not None and len(ix) == len(labels), "WISDM raw timebase")
                part = slice(row, row + size)
                segment = interpolate_watch(x[part], timestamps[part])
                resampled.append(segment)
                n_out = len(segment)
            record = [
                len(self.members),
                row,
                self.kept + produced,
                n_out,
                int(labels[row]),
                reason,
            ]
            if timestamps is not None:
                end = row + size - 1
                record.extend([int(timestamps[row]), int(timestamps[end])])
            if self.resample:
                record.extend([size, int(timestamps[row]) + (n_out - 1) * STEP_NS])
            self.segments.append(record)
            produced += n_out
        self.members.append(
            {"subject": int(subject), "source": source, "rows": len(labels), "kept": produced}
        )
        self.breaks.update(reasons)
        self.rows += len(labels)
        self.kept += produced
        if self.resample:
            lengths = [len(v) for v in resampled]
            xx, yy = np.concatenate(resampled), np.repeat(labels[ix[starts]], lengths)
        else:
            xx, yy = x[ix], labels[ix]
        self.batches.append(
            (
                xx,
                yy.astype(np.int16),
                np.full(produced, subject, dtype=np.int16),
                np.repeat(ids, lengths),
            )
        )

    def finish(self):
        x, y, sub, seq = [np.concatenate(a) for a in zip(*self.batches)]
        self.batches.clear()
        check(len(x) == len(y) == len(seq) == len(sub) == self.kept, "count mismatch")
        check(np.array_equal(np.unique(sub), list(self.people)), "subject coverage")
        check(np.array_equal(np.unique(y), np.arange(len(self.classes))), "class coverage")
        check(
            seq[0] == 0
            and seq[-1] + 1 == len(self.segments)
            and np.isin(np.diff(seq), (0, 1)).all(),
            "sequence ordering",
        )
        check(
            not np.any(((np.diff(y) != 0) | (np.diff(sub) != 0)) & (np.diff(seq) == 0)),
            "cross-subject or cross-label sequence",
        )
        result = dict(x=x, y=y, sub=sub, seq=seq, hz=np.int32(self.hz))
        report = dict(
            uci=self.uci,
            name=self.name,
            sensor=self.sensor,
            hz=self.hz,
            source_url=f"https://archive.ics.uci.edu/dataset/{self.uci}",
            protocol=NOTES[self.uci],
            raw_rows=self.rows,
            kept=self.kept,
            excluded=self.rows - self.kept,
            subjects=len(self.people),
            subject_ids=list(self.people),
            classes=len(self.classes),
            raw_code_by_y=list(self.classes),
            samples_by_y=np.bincount(y).tolist(),
            sequences=len(self.segments),
            sequence_starts=dict(self.breaks),
            sequence_key=(
                "indexed by seq; zero-based rows in raw source and NPZ. "
                "DSADS raw row indexes the concatenated files."
            ),
            sequence_columns=[
                "source_index",
                "raw_start",
                "npz_start",
                "length",
                "y",
                "start_reason",
            ],
            sources=self.members,
            sequence_records=self.segments,
            **self.extra,
        )
        if self.uci == 507:
            report["sequence_columns"].extend(["first_timestamp_ns", "last_timestamp_ns"])
        if self.resample:
            report.update(
                variant="507r",
                excluded=0,
                resampling_delta=self.kept - self.rows,
                resampled_step_ns=STEP_NS,
                protocol=(
                    "Watch acceleration, source order. Split on changes of "
                    "activity, then dt <= 0 or dt > 250 ms. Linear interpolation "
                    "on each axis from the first timestamp of each sequence in "
                    "50 ms steps up to and including the last in-range grid point. "
                    "No extrapolation, no cross-boundary interpolation. Kept "
                    "counts refer to output points. Excluded counts raw labels "
                    "discarded before resampling."
                ),
            )
            report["sequence_columns"].extend(["raw_length", "grid_last_timestamp_ns"])
        return result, report


def mhealth(z, out):
    for who in out.people:
        member = f"MHEALTHDATASET/mHealth_subject{who}.log"
        with z.open(member) as stream:
            d = np.loadtxt(stream, usecols=(14, 15, 16, 23), dtype=np.float32, ndmin=2)
        labels = d[:, 3].astype(np.int16)
        check(np.array_equal(d[:, 3], labels) and labels.min() >= 0, member)
        out.add(who, member, d[:, :3], labels - 1)


def hapt_labels(n, intervals):
    """Assume one-based closed intervals. Adjacent [a,b], [b+1,c] do not overlap."""
    labels = np.full(n, -1, dtype=np.int16)
    prev = 0
    for activity, lo, hi in intervals:
        check(
            prev < lo <= hi <= n and 1 <= activity <= 12,
            f"HAPT bounds/overlap: {activity}, {lo}, {hi}, previous {prev}, length {n}",
        )
        if activity <= 6:
            labels[lo - 1 : hi] = activity - 1
        prev = hi
    return labels


def hapt(z, out):
    with z.open("RawData/labels.txt") as stream:
        labels = np.loadtxt(stream, dtype=np.int64, ndmin=2)
    check(labels.shape[1] == 5, "HAPT annotation schema")
    members = set()
    for exp in np.unique(labels[:, 0]):
        intervals = labels[labels[:, 0] == exp]
        who = int(intervals[0, 1])
        check(np.all(intervals[:, 1] == who), f"HAPT user mismatch in exp {exp}")
        member = f"RawData/acc_exp{exp:02}_user{who:02}.txt"
        members.add(member)
        with z.open(member) as stream:
            x = np.loadtxt(stream, dtype=np.float32, ndmin=2)
        out.add(who, member, x, hapt_labels(len(x), intervals[:, 2:]))
    check(
        members == {n for n in z.namelist() if n.startswith("RawData/acc_exp")},
        "unmatched HAPT recording",
    )
    durations = labels[:, 4] - labels[:, 3] + 1
    out.extra.update(
        excluded_transition_samples=int(durations[labels[:, 2] > 6].sum()),
        excluded_unannotated_samples=out.rows - int(durations.sum()),
    )


def dsads(z, out):
    for who in out.people:
        for activity in out.classes:
            prefix = f"data/a{activity:02}/p{who}/"
            x = np.empty((60 * 125, 3), dtype=np.float32)
            for i in range(60):
                member = prefix + f"s{i+1:02}.txt"
                with z.open(member) as stream:
                    a = np.loadtxt(
                        stream, dtype=np.float32, delimiter=",", usecols=(9, 10, 11), ndmin=2
                    )
                check(a.shape == (125, 3), f"DSADS segment size in {member}")
                x[i * 125 : (i + 1) * 125] = a
            out.add(who, prefix + "s01..s60.txt", x, np.full(len(x), activity - 1))


def watch_rows(raw, who):
    """Parse the watch records without converting integer timestamps to floats."""
    dtype = np.dtype(
        [
            ("subject", "i8"),
            ("activity", "S8"),
            ("ts", "i8"),
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
        ]
    )
    rows = np.loadtxt(
        BytesIO(raw.replace(b";", b"")), dtype=dtype, delimiter=",", ndmin=1, comments=None
    )
    check(len(rows) and np.all(rows["subject"] == who), f"WISDM subject {who}")
    activity = np.char.strip(rows["activity"])
    labels = np.full(len(rows), -1, dtype=np.int16)
    for i, key in enumerate(WISDM_CODES):
        labels[activity == key.encode("ascii")] = i
    check(
        np.all(labels >= 0),
        f"unexpected WISDM code in {who}: {np.unique(activity[labels < 0])}",
    )
    return np.column_stack([rows[k] for k in "xyz"]), labels, rows["ts"]


def wisdm(z, out):
    # UCI 507 is a nested ZIP. Only raw watch acceleration is in scope.
    with ZipFile(BytesIO(z.read("wisdm-dataset.zip"))) as inner:
        files = {}
        pattern = r"(?:.*/)?raw/watch/accel/data_(\d+)_accel_watch\.txt"
        for name in inner.namelist():
            match = re.fullmatch(pattern, name)
            if match and "__MACOSX" not in name:
                who = int(match[1])
                check(who not in files, f"duplicate watch file for {who}")
                files[who] = name
        check(set(files) == set(out.people), f"WISDM watch subjects {sorted(files)}")
        median_steps = []
        dt_counts = Counter()
        for who in sorted(files):
            member = files[who]
            x, labels, ts = watch_rows(inner.read(member), who)
            dt = np.diff(ts)
            med = float(np.median(dt))
            check(10_000_000 <= med <= 150_000_000, f"WISDM timestamp units for {who}: {med}")
            median_steps.append(med)
            dt_counts.update(
                nonmonotonic=int((dt < 0).sum()),
                repeated=int((dt == 0).sum()),
                step_gt_250ms=int((dt > GAP_NS).sum()),
                label_change=int((np.diff(labels) != 0).sum()),
            )
            out.add(who, "wisdm-dataset.zip/" + member, x, labels, ts)
            out.members[-1]["median_step_ns"] = med
        out.extra.update(
            interval_unit="ns",
            gap_threshold_ns=GAP_NS,
            median_step_range_ns=[min(median_steps), max(median_steps)],
            all_events_before_priority=dict(dt_counts),
        )


READERS = {319: mhealth, 341: hapt, 256: dsads, 507: wisdm}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def read_dataset(source, uci, resample=False):
    path = source / f"{uci}.zip"
    sha = digest(path)
    meta = path.with_suffix(".json")
    if meta.exists():
        acquired = json.loads(meta.read_text(encoding="utf-8-sig"))
        check(acquired["uci"] == uci and sha == acquired["sha256"], f"source identity {uci}")
    out = Traces(uci, resample=resample)
    with ZipFile(path) as z:
        check(len(set(z.namelist())) == len(z.namelist()), f"duplicate ZIP names in {path}")
        READERS[uci](z, out)
    arrays, report = out.finish()
    report.update(
        archive=path.name,
        sha256=sha,
        numpy=np.__version__,
        python=sys.version.split()[0],
        script_sha256=digest(Path(__file__)),
    )
    return arrays, report


def write_dataset(folder, arrays, report):
    """Stage both artifacts locally. Re-open the NPZ before publishing its report."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{report.get('variant', report['uci'])}.npz"
    with NamedTemporaryFile(dir=folder, suffix=".npz.part", delete=False) as f:
        tmp = Path(f.name)
        np.savez_compressed(f, **arrays)
    with np.load(tmp, allow_pickle=False) as saved:
        check(set(saved.files) == set(arrays), "output keys")
        for key, array in arrays.items():
            a = saved[key]
            check(a.dtype == array.dtype and np.array_equal(a, array), f"{key}: output changed")
    report.update(npz_sha256=digest(tmp))
    with NamedTemporaryFile(dir=folder, suffix=".json.part", delete=False) as f:
        tmp_report = Path(f.name)
        f.write(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
        )
    tmp.replace(path)
    tmp_report.replace(path.with_suffix(".json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--ids", choices=tuple(READERS), type=int, nargs="+")
    p.add_argument(
        "--resample", action="store_true", help="produce 507r only, leaving 507 intact"
    )
    p.add_argument("--check-only", action="store_true", help="validate without writing files")
    args = p.parse_args()
    check(
        args.source.resolve() != args.destination.resolve(), "keep raw and processed separate"
    )
    if args.resample and args.ids not in (None, [507]):
        p.error("--resample supports only --ids 507")
    for uci in args.ids or ([507] if args.resample else list(READERS)):
        arrays, report = read_dataset(args.source, uci, resample=args.resample)
        if not args.check_only:
            write_dataset(args.destination, arrays, report)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k not in ("sources", "sequence_records", "subject_ids")
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
