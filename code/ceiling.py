"""Descriptive identity check, no change to selectors, scores or thresholds.
Because the source symbol maximizes each term, the reference attains
the largest possible score over any sequence of reports."""

from pathlib import Path
import pandas as pd, numpy as np, json, sys

p = Path(sys.argv[1])
df = pd.read_csv(p / "numeric/bounds.csv")
out = []
for d in [256, 319, 341, 507]:
    md = json.loads((p / "out" / str(d) / "models.json").read_text())
    for j, m in enumerate(md):
        if m["role"] != "owner" or m["child"] != "orig":
            continue
        with np.load(p / "analysis" / f"{d}-{j}-scores.npz") as f:
            for r in df[(df.dataset == d) & (df.owner == m["tag"])].itertuples():
                z = f[f"{j}_{r.k}_{r.method}_{r.seed}_nominal"]
                assert z[j].max() == z.max()
                cap = z[j].max() / 8
                assert r.tau <= cap
                if r.tau == cap:
                    assert r.accept == r.fa == 0
                out.append(
                    dict(
                        dataset=d,
                        owner=m["tag"],
                        k=r.k,
                        method=r.method,
                        seed=r.seed,
                        cap=cap,
                        tau=r.tau,
                        saturated=int(cap == r.tau),
                        zero=int(r.accept == 0),
                        tpr=r.accept,
                        fa=r.fa,
                    )
                )
data = pd.DataFrame(out)
data.to_csv(p / "numeric/ceiling.csv", index=False)
print(data[data.method == "optimal_diff"].groupby("k")[["saturated", "zero"]].sum())
print(data[data.k == 4].groupby("method")[["saturated", "zero"]].mean().round(4))
print(
    data[(data.k == 4) & (data.method == "optimal_diff") & (data.saturated == 1)].to_string(
        index=False
    )
)
