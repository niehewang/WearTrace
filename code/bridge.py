"""Check design-only bounds on the fitted contrast score. No tuning or model changes."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate import load, native, ids


def certify(o, b, p, nc):
    n = o.shape[-1]
    # b: simulated update x profile x report, p: peer x profile x report.
    radius = (b != o).sum(-1).max(0)
    delta = (p.reshape(-1, n)[:, None, :] != o).sum(-1).min(0)
    # Use integer peer counts for exact comparisons, even with repeated labels.
    grid = np.arange(nc)
    mask = o[..., None] == grid
    table = len(p) * mask - (p[..., None] == grid).sum(0)
    q = table.max(-1)
    assert np.array_equal(q, table[mask].reshape(o.shape))
    worst = q - table.min(-1)
    best = q - np.where(mask, -len(p) - 1, table).max(-1)
    assert np.all(worst >= best) and np.min(best) >= 0
    low = q.sum(-1) - (np.sort(worst, axis=-1)[:, ::-1] * (np.arange(n) < radius[:, None])).sum(
        -1
    )
    high = q.sum(-1) - (np.sort(best, axis=-1) * (np.arange(n) < delta[:, None])).sum(-1)
    basic = (delta - 2 * radius).min() + delta.min() - n
    return (delta - radius).min(), basic, low.min() / len(p), high.max() / len(p)


def collect(root):
    frame = pd.read_csv(root / "numeric/bounds.csv", float_precision="round_trip")
    out = []
    for d in (256, 319, 341, 507):
        m, meta, z, x = load(root / "out" / str(d))
        raw = native(z["raw"])
        sel = pd.read_csv(root / "analysis" / f"{d}-selections.csv")
        for src in ids(m, "owner", children=["orig"]):
            a, i, name = [m[src][key] for key in ["arch", "i", "tag"]]
            sh = ids(m, "owner", a, i, ["p20", "p35", "q5", "short"])
            bank = ids(m, "peer", a)
            for r in sel[(sel.owner == name) & (sel.method == "optimal_diff")].itertuples():
                s = np.fromstring(str(r.clips), dtype=int, sep=" ")
                T = raw[:, :, s].reshape(len(m), 6, -1)
                margin, basic, low, high = certify(T[src], T[sh], T[bank], meta["c"])
                t = frame[
                    (frame.dataset == d)
                    & (frame.owner == name)
                    & (frame.method == r.method)
                    & (frame.k == r.k)
                ].iloc[0]
                assert (
                    t.margin == margin
                    and t.pass_min >= low
                    and t.fail_max <= high
                    and t.dc >= low - high >= basic
                )
                out.append(
                    dict(
                        dataset=d,
                        arch=a,
                        owner=name,
                        k=r.k,
                        margin=margin,
                        basic=basic,
                        low=low,
                        high=high,
                        bound=low - high,
                        gap=t.dc,
                        tau=t.tau,
                        strict=int(low > high),
                        threshold=int(low > t.tau >= high),
                    )
                )
    df = pd.DataFrame(out)
    assert len(df) == 320
    df.to_csv(root / "numeric/bridge.csv", index=False)
    print((df.set_index("k")[["basic", "bound", "gap"]] > 0).groupby("k").sum())
    print(df.groupby("k")[["strict", "threshold"]].sum())
    ix = ["dataset", "arch", "owner"]
    nom = frame[frame.k == 4]
    a = nom[nom.method == "optimal_diff"].set_index(ix)
    b = nom[nom.method == "margin_diff"].set_index(ix)
    print(pd.crosstab(np.sign(a.margin - b.margin), np.sign(a.auc - b.auc)))
    print(a.rotations.sum(), a.unique.value_counts())
    print(pd.crosstab(a.auc == 1, a["accept"] == 1))
    print(pd.crosstab(a.test_gap > 0, a["accept"] == 1))


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
