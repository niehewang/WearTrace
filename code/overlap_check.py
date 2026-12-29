"""Detect repeated records and cross-split overlap in the four datasets.

The optional --grid-only skips the additional all-sample-offset check.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_digest(path):
    with path.open("rb") as src:
        return sha256(src.read()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_raw(data):
    """Compare exact text records after dropping line terminators only."""
    evidence = {}
    with ZipFile(data / "256.zip") as archive:
        for act in (17, 18):

            def records(who):
                return [
                    line
                    for j in range(1, 61)
                    for line in archive.read(f"data/a{act}/p{who}/s{j:02}.txt").splitlines()
                ]

            a, b = records(4), records(8)
            require(
                len(a) == len(b) == 7500 and a[:-10] == b[10:] and a != b,
                f"DSADS a{act} changed",
            )
            require(all(len(x.split(b",")) == 45 for x in a + b), "DSADS row width")
            evidence[f"256 a{act} p4[0:7490] = p8[10:7500]"] = sha256(
                b"\n".join(a[:-10])
            ).hexdigest()
    with ZipFile(data / "507.zip") as z, ZipFile(
        BytesIO(z.read("wisdm-dataset.zip"))
    ) as archive:
        lines = archive.read(
            "wisdm-dataset/raw/watch/accel/data_1629_accel_watch.txt"
        ).splitlines()
        require(len(lines) == 129808 and lines[:64904] == lines[64904:], "WISDM 1629 changed")
        evidence["507 watch 1629 [0:64904] = [64904:129808]"] = sha256(
            b"\n".join(lines[:64904])
        ).hexdigest()
    return evidence


def pairs(x, starts, width):
    """Discard unique prefixes cheaply, then compare every byte of potential matches."""
    u = x.view(np.uint32)
    key = np.zeros(len(starts), np.uint64)
    # Any equal pair has the same key. A collision only triggers a full check.
    for offset in (0, width // 2, width - 1):
        for axis in range(3):
            key *= 1000003
            key ^= u[starts + offset, axis]
    order = key.argsort(kind="stable")
    same = np.flatnonzero(key[order[1:]] == key[order[:-1]])
    seen = defaultdict(list)
    for i in starts[order[np.union1d(same, same + 1)]]:
        prior = seen[x[i : i + width].tobytes(order="C")]
        for j in prior:
            yield int(j), int(i)
        prior.append(i)


def inspect_dataset(path, k, salt, all_offsets):
    report = read_json(path.with_suffix(".json"))
    require(file_digest(path) == report["npz_sha256"], f"wrong input {k}")
    if k == "507":
        require(report.get("variant") == "507r", "requires resampled WISDM")
    with np.load(path, allow_pickle=False) as z:
        x, y, sub, seq = (z[name] for name in ("x", "y", "sub", "seq"))
        h = int(z["hz"])
    require(x.dtype == np.float32 and x.shape == (len(sub), 3), "unexpected input format")
    people = np.random.default_rng(salt + int(k)).permutation(np.unique(sub))
    n = max(1, round(0.2 * len(people)))
    groups = {"train": people[2 * n :], "audit": people[n : 2 * n], "utility": people[:n]}
    who = {int(p): role for role, members in groups.items() for p in members}
    bounds = np.r_[
        0,
        1 + np.flatnonzero((np.diff(seq) != 0) | (np.diff(sub) != 0) | (np.diff(y) != 0)),
        len(y),
    ]
    spans = list(zip(bounds[:-1], bounds[1:]))
    pool = np.concatenate(
        [np.arange(a, b - 10 * h + 1, 10 * h) for a, b in spans if who[sub[a]] == "audit"]
    )
    base = np.random.default_rng(salt + 100 * int(k)).permutation(pool)[:384][:96]
    require(len(base) == 96 and np.all(np.diff(np.sort(base)) >= 10 * h), "audit base overlap")
    result = {
        "groups": {name: v.tolist() for name, v in groups.items()},
        "base96_sha256_le_i8": sha256(base.astype("<i8").tobytes()).hexdigest(),
        "distinct_unrotated_10s": len({x[b : b + 10 * h].tobytes() for b in base}),
    }

    def tag(i):
        return f"{who[sub[i]]}/p{sub[i]}/y{y[i]}"

    for step in [round(0.4 * h), 1] if all_offsets else [round(0.4 * h)]:
        starts = np.concatenate([np.arange(a, b - 2 * h + 1, step) for a, b in spans])
        counts = Counter()
        for l, r in pairs(x, starts, 2 * h):
            counts[(tag(l), tag(r), r - l)] += 1
        result[f"2s_step_{step}"] = {
            "windows": len(starts),
            "exact_pairs": sum(counts.values()),
            "by_pair": [
                dict(left=l, right=r, delta=d, count=c)
                for (l, r, d), c in sorted(counts.items())
            ],
        }
    if k == "256":
        affected = np.flatnonzero((sub[base] == 4) & np.isin(y[base], [16, 17]))
        for j in affected:
            i = base[j]
            r = i + 570010
            require(
                sub[r] == 8
                and y[r] == y[i]
                and seq[r] == seq[r + 10 * h - 1]
                and x[i : i + 10 * h].tobytes() == x[r : r + 10 * h].tobytes(),
                "DSADS base mismatch",
            )
        result["affected_base_ids_zero_based"] = affected.tolist()
        result["affected_pool_rows_zero_based"] = [
            96 * m + int(j) for m in range(13) for j in affected
        ]
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--grid-only", action="store_true")
    args = cli.parse_args()
    cfg = read_json(args.inputs / "config.json")
    payload = args.inputs / "inputs"
    for k in cfg["datasets"]:
        src = read_json(payload / f"{k}-source.json")
        require(file_digest(args.data / f"{k}.zip") == src["sha256"], f"wrong archive {k}")
    evidence = {"raw_equal_sha256_lf_joined": check_raw(args.data)}
    for k in cfg["datasets"]:
        evidence[k] = inspect_dataset(payload / f"{k}.npz", k, cfg["salt"], not args.grid_only)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
