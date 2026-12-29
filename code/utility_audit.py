"""Quantify the effect of cross-ID duplicate DSADS signal intervals, unchanged weights."""

from pathlib import Path
import pandas as pd
import numpy as np
import json, sys


def evaluate(root):
    path = root / "out/256"
    md = json.loads((path / "models.json").read_text())
    x = np.load(path / "replay.npz")
    z = np.load(path / "labels.npz")["test"]
    raw = np.load(root / "input/inputs/256.npz")
    assert np.array_equal(x["test_y"], raw["y"][x["test_i"]])
    assert np.array_equal(x["test_sub"], raw["sub"][x["test_i"]])
    mask = (x["test_sub"] == 8) & np.isin(x["test_y"], [16, 17])
    assert mask.sum() == 1492 and (~mask).sum() == 26856
    for lab in (16, 17):
        u, v = [raw["x"][(raw["sub"] == s) & (raw["y"] == lab)] for s in [4, 8]]
        assert np.array_equal(u[:-10], v[10:])
    rows = []
    for m, pred in zip(md, z):
        for mode, keep in [("full", np.ones(len(mask), bool)), ("exclude", ~mask)]:
            y = x["test_y"][keep]
            right = pred[keep] == y
            assert len(np.unique(y)) == 19
            rows.append(
                dict(
                    arch=m["arch"],
                    model=m["tag"],
                    role=m["role"],
                    child=m["child"],
                    mode=mode,
                    n=len(y),
                    acc=right.mean(),
                    macro=np.mean([right[y == i].mean() for i in range(19)]),
                )
            )
    df = pd.DataFrame(rows)
    (root / "numeric").mkdir(exist_ok=True)
    df.to_csv(root / "numeric/dsads_duplicates.csv", index=False)
    print(
        df.query("role=='owner' & child in ['orig','ft','p30','q4']")
        .groupby(["child", "mode"])[["acc", "macro"]]
        .mean()
    )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
