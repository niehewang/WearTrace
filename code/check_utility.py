"""Verify test predictions and describe task performance. Does not involve any model screening."""

from pathlib import Path
import sys, numpy as np, pandas as pd, json

p = Path(sys.argv[1])
rows = []
for d in ["256", "319", "341", "507"]:
    folder = p / "out" / d
    m = json.loads((folder / "models.json").read_text())
    x = np.load(folder / "replay.npz")
    pred = np.load(folder / "labels.npz")["test"]
    y = x["test_y"]
    for i, v in enumerate(m):
        if v["role"] != "owner":
            continue
        acc = pred[i] == y
        rows.append(
            dict(
                dataset=d,
                arch=v["arch"],
                idx=v["i"],
                child=v["child"],
                acc=acc.mean(),
                balanced=np.mean([acc[y == lab].mean() for lab in np.unique(y)]),
                macro_user=np.mean(
                    [acc[x["test_sub"] == person].mean() for person in np.unique(x["test_sub"])]
                ),
                params=v["params"],
            )
        )
df = pd.DataFrame(rows)
df.to_csv(p / "numeric/utility_check.csv", index=False)
print(
    df.pivot_table(index=["dataset", "arch"], columns="child", values="acc")
    .round(4)
    .to_string()
)
print(
    df.query("child=='orig'")
    .groupby(["dataset", "arch"])[["balanced", "macro_user", "params"]]
    .mean()
    .round(4)
)
