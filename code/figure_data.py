"""Reduce the validated panel to portable files for quantitative figures."""

from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from evaluate import native, load, ids


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-13)


def persist(df, out, name):
    path = out / (name + ".csv")
    df.to_csv(path, index=False)
    verify = pd.read_csv(path, float_precision="round_trip")
    assert list(df.columns) == list(verify.columns) and len(df) == len(verify)
    for col in df.select_dtypes("number"):
        close(df[col], verify[col])


def extract(root, out):
    out.mkdir(exist_ok=True, parents=True)
    cond = pd.read_csv(root / "stats/conditions.csv")
    nom = cond.query("scenario=='nominal' & child in ['q4','p30','ft']")
    methods = ["optimal_diff", "akh", "fbi", "it", "sac", "signedmean_diff"]
    rate = (
        nom.groupby(["k", "method"])[["auc", "worst_auc", "tpr", "fa_any"]].mean().reset_index()
    )
    rate = rate[rate.method.isin(methods)]
    assert len(rate) == 30
    m = pd.read_csv(root / "stats/means.csv").query("level=='overall'").set_index("method")
    for r in rate.query("k==4").itertuples():
        for v in ["auc", "worst_auc", "tpr", "fa_any"]:
            close(getattr(r, v), m.loc[r.method, v])
    persist(rate, out, "budget")
    s = pd.read_csv(root / "numeric/scores.csv")
    assert len(s) == 64 * 27 * 6 and len(s.drop_duplicates(["dataset", "arch", "owner"])) == 64
    close((s.query("kind!='independent'").gap > 0).mean(), m.loc["optimal_diff", "tpr"])
    close((s.query("kind=='independent'").gap > 0).mean(), m.loc["optimal_diff", "fpr"])
    dist = s[["kind", "gap"]].value_counts().reset_index(name="count")
    persist(dist, out, "slack")
    b = pd.read_csv(root / "numeric/bounds.csv", float_precision="round_trip")
    stats = b[b.method == "optimal_diff"].copy()
    assert len(stats) == 320
    persist(
        stats[
            [
                "dataset",
                "arch",
                "owner",
                "k",
                "margin",
                "upper",
                "dc",
                "test_gap",
                "unique",
                "rotations",
            ]
        ],
        out,
        "design",
    )
    stab = (
        pd.read_csv(root / "numeric/stability.csv")
        .groupby("edits")[["tp", "tn", "simpletp", "simpletn"]]
        .mean()
        .reset_index()
    )
    persist(stab, out, "stability")
    # Integer win counts (including half ties) avoid numerical ambiguity at median.
    owners = stats[stats.k == 4].copy()
    owners["wins"] = (owners.auc * 2 * 24 * 3 * 6).round().astype(int)
    close(owners["wins"], owners.auc * 2 * 24 * 3 * 6)
    owners["dist"] = (owners.wins - owners.wins.median()).abs()
    chosen = [
        owners.sort_values([key, "dataset", "arch", "owner"]).iloc[0]
        for key in ("dist", "wins")
    ]
    records = []
    for kind, o in zip(["Median", "Lowest"], chosen):
        d = str(o.dataset)
        name = o.owner
        a = o.arch
        md, meta, z, x = load(root / "out" / d)
        src = next(i for i, v in enumerate(md) if v["tag"] == name)
        (peer,) = ids(md, "neg", a, 0)
        (child,) = ids(md, "owner", a, md[src]["i"], ["q4"])
        plan = (
            pd.read_csv(root / "analysis" / f"{d}-selections.csv")
            .query("owner==@name & k==4 & method=='optimal_diff'")
            .iloc[0]
        )
        sel = np.array(list(map(int, plan.clips.split())))
        raw = z["raw"][[src, child, peer]]
        traces = native(raw)[:, 4]
        orig = sel % meta["base_n"]

        def item(j, tag):
            clip = sel[j]
            base = orig[j]
            wave = (x["replay"][clip] - np.asarray(meta["mean"])[:, None]) / np.asarray(
                meta["std"]
            )[:, None]
            return dict(
                kind=tag,
                dataset=d,
                arch=a,
                owner=name,
                auc=o.auc,
                idx=int(clip),
                base=int(base),
                mount=x["mount"][clip].tolist(),
                truth=int(x["label"][clip]),
                hz=meta["hz"],
                wave=wave.tolist(),
                phase=0,
                window=5,
                original=traces[:, base].tolist(),
                rotated=traces[:, clip].tolist(),
                raw=raw[:, clip, 0].tolist(),
            )

        records.append(item(0, kind))
        if not np.any(traces[1:, sel[0]] != traces[0, sel[0]]) or not np.any(
            traces[:, orig[0]] != traces[:, sel[0]]
        ):

            def disagree(keys):
                return (traces[0, keys] != traces[2, keys]).sum(-1)

            j = int(np.argmax(disagree(sel) - disagree(orig)))
            if j:
                records.append(item(j, kind + " extra"))
    path = out / "traces.json"
    path.write_text(json.dumps(records, indent=1))
    assert records == json.loads(path.read_text())
    for r in records:
        print({k: v for k, v in r.items() if k not in ("wave", "raw")})
    print("Checked", out)


if __name__ == "__main__":
    extract(*map(Path, sys.argv[1:]))
