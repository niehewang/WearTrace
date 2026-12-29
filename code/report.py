"""Aggregate primary endpoints from postprocessing, without tuning on them."""

import pandas as pd, numpy as np, json, sys
from pathlib import Path


def report(root):
    out = root / "summary"
    out.mkdir(exist_ok=True)
    stats = root / "stats"
    n = root / "numeric"
    cond = pd.read_csv(stats / "conditions.csv")
    fx = pd.read_csv(stats / "effects.csv")
    main = "optimal_diff"
    nom = cond[cond.scenario.eq("nominal")]
    k4 = cond[cond.k.eq(4)]
    p = k4[k4.child.isin(["p30", "q4", "ft"])]
    m = p[p.method.eq(main)]
    f = m[m.scenario.eq("nominal")]
    assert len(f) == 4 * 2 * 3 * 6
    diag = ["auc", "worst_auc", "tpr", "fpr", "fa_any"]

    def group(df, by, name, fields=diag):
        df.groupby(by)[fields].mean().reset_index().to_csv(out / (name + ".csv"), index=False)

    group(p, ["scenario", "method"], "robust")
    group(m, ["scenario", "dataset"], "shift")
    group(f, ["dataset", "arch"], "backbone")
    group(f, ["dataset", "child"], "core")
    group(f, ["firm"], "firmware")
    group(nom[nom.child.isin(["q4", "p30", "ft"])], ["method", "k"], "budget")
    group(nom[nom.k.eq(4)], ["method", "child"], "transform")
    group(nom[nom.k.eq(4)], ["dataset", "method", "child"], "transforms_by_data")
    group(p[p.scenario.eq("nominal")], ["dataset", "method"], "dataset")
    perf = fx[(fx.level == "overall") & (fx.metric == "auc")].sort_values(
        "comparator_mean", ascending=False
    )
    perf.to_csv(out / "contrasts.csv", index=False)
    primary = perf[perf.comparator.isin(["akh", "fbi", "it", "sac"])]
    assert len(primary) == 4
    score = f.auc.mean()
    assert np.allclose(primary.main_mean, score)
    primary_decision = dict(
        auc=score,
        lb=primary.lo95.to_list(),
        comparators=primary.comparator.to_list(),
        result=bool(score >= 0.85 and (primary.lo95 > 0).all()),
    )
    (out / "decision.json").write_text(json.dumps(primary_decision, indent=2))
    print(primary_decision)
    util = pd.concat([pd.read_csv(z) for z in (root / "analysis").glob("*-utility.csv")])
    assert len(util) == 1240
    group(
        util[util.role == "owner"],
        ["dataset", "arch", "child"],
        "utility",
        ["accuracy", "macro", "params"],
    )
    group(
        util[util.role == "owner"], ["dataset", "child"], "utility_mean", ["accuracy", "macro"]
    )
    group(util, ["dataset", "role", "child"], "utility_roles", ["accuracy", "macro"])
    b = pd.read_csv(n / "bounds.csv", float_precision="round_trip")
    b["pos"] = b.margin > 0
    b["dpos"] = b.dc > 0
    b["heldout"] = b.test_gap > 0
    b["gap"] = b.integer_gap
    b["optimal"] = (b.gap == 0).astype(float).where(b.method.eq(main))
    b.loc[b.method != main, "upper"] = np.nan
    b["cal_sep"] = (b.tau >= b.fail_max) & (b.tau < b.pass_min)
    b["radius"] = np.maximum(0, np.floor((b.margin - 1) / 2))
    b["rotation_rate"] = b.rotations / b.k
    fields = [
        "margin",
        "upper",
        "gap",
        "pos",
        "dpos",
        "dc",
        "optimal",
        "heldout",
        "cal_sep",
        "unique",
        "rotation_rate",
        "radius",
        "auc",
        "accept",
        "fa",
    ]
    group(b, ["k", "method"], "bound_mean", fields)
    group(b[(b.method == main) & (b.k == 4)], ["dataset"], "bound_detail", fields)
    st = pd.read_csv(n / "students.csv")
    group(
        st,
        ["method"],
        "student",
        ["sep_auc", "src_auc", "sep_worst", "tpr", "sep_fpr", "sep_fa"],
    )
    group(
        st[st.method == main],
        ["dataset"],
        "students_by_data",
        ["sep_auc", "src_auc", "sep_worst", "tpr", "sep_fpr", "sep_fa"],
    )
    group(
        pd.read_csv(n / "stability.csv"),
        ["edits"],
        "stability",
        ["tp", "tn", "simpletp", "simpletn"],
    )
    owners = pd.read_csv(stats / "owners.csv").query("method==@main")
    assert len(owners) == 64
    owners.sort_values("auc").to_csv(out / "owners.csv", index=False)
    for d in [256, 319, 341, 507]:
        j = root / "out" / str(d)
        meta = json.loads((j / "meta.json").read_text())
        print(d, "records", meta["base_n"], meta["train_n"], meta["test_n"])
    print("Wrote summaries to", out)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
