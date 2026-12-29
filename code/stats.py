"""Conditional, paired owner-level analysis of a complete WearTrace evaluation.

Usage: python code/stats.py eval.csv stats_out --main optimal_diff
Only fixed-budget nominal rows drive inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

CELL = ["dataset", "arch"]
OWN = CELL + ["owner", "method"]
PLAN = OWN + ["k", "scenario", "seed"]
KEY = PLAN + ["child", "firm"]
METRICS = ["worst_auc", "auc", "tpr", "fpr", "fa_any"]
RANK_METRICS = ("worst_auc", "auc")
DIAG = ["margin", "unique", "threshold"]
COLUMNS = KEY + METRICS + DIAG
CHILD = ("q4", "p30", "ft")
ARCH = ("cnn", "res")
EPS = 1e-7
ALPHA = 0.05


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_rows(ok, data, message):
    if not ok.all():
        first = data.loc[~ok, KEY].iloc[0].to_dict()
        raise ValueError(f"{message}, first failing key {first}")


def read_input(path):
    # Preserve identifiers such as 001, NA, etc. Missing keys are never implicit.
    df = pd.read_csv(
        path,
        dtype={k: str for k in KEY},
        keep_default_na=False,
        na_values={"margin": [""]},
        usecols=lambda k: k in COLUMNS,
        float_precision="round_trip",
        encoding="utf-8-sig",
    )
    missing = sorted(set(COLUMNS) - set(df))
    require(not missing and len(df), f"empty table or missing columns {missing}")
    df = df[COLUMNS].copy()
    for name in KEY:
        df[name] = df[name].str.strip()
        require(df[name].ne("").all(), f"empty {name}")
    for name in ["k"] + METRICS + DIAG:
        df[name] = pd.to_numeric(df[name], errors="raise")
        valid = np.isfinite(df[name])
        if name == "margin":
            # Repeated anchors are outside the clip-selector objective.
            valid |= df[name].isna() & df.method.isin(["period", "period_tail"])
        require(valid.all(), f"non-finite {name}")
    require(((df.k > 0) & (df.k % 1 == 0)).all(), "k must be a positive integer")
    df["k"] = df.k.astype(int)
    check_rows(~df.duplicated(KEY, keep=False), df, "duplicate evaluation")
    for col in METRICS:
        check_rows(df[col].between(0, 1), df, f"{col} outside [0, 1]")
    check_rows(df.tpr.isin([0, 1]), df, "tpr must be a binary decision")
    check_rows(df.unique.ge(0), df, "negative unique")
    return df.sort_values(KEY, ignore_index=True)


def validate_primary(data, main):
    base = data.loc[
        (data.scenario == "nominal")
        & (data.k == 4)
        & data.arch.isin(ARCH)
        & data.child.isin(CHILD)
    ].copy()
    require(base.dataset.nunique() == 4, "expected four nominal datasets")
    require(
        base[CELL].drop_duplicates().shape[0] == 8, "expected both cnn and res in each dataset"
    )
    methods = sorted(base.method.unique())
    require(main in methods and len(methods) >= 2, "main method or comparator missing")
    # An entirely absent method, owner or firmware cannot be discovered from a CSV
    # alone. The observed roster is also exported for comparison to the run plan.
    n_firm = base.firm.nunique()
    require(n_firm >= 2, "at least two nominal firmware configurations are required")
    require(base.groupby(CELL).owner.nunique().min() >= 2, "need >=2 owners per cell")
    require(
        base.groupby(CELL + ["owner"]).method.nunique().eq(len(methods)).all(),
        "methods must be paired on the same owners",
    )
    counts = base.groupby(OWN).seed.nunique()
    require(
        counts.isin([1, 3]).all() and counts.groupby("method").nunique().eq(1).all(),
        "a primary method must use one seed everywhere or three seeds everywhere",
    )
    require(
        base.groupby(PLAN).size().eq(len(CHILD) * n_firm).all(),
        "incomplete primary child x firmware grid",
    )
    # Equal cardinality above implies the full Cartesian grid given unique KEYs.
    by_child = base.groupby(PLAN + ["child"], sort=False)
    by_firm = base.groupby(PLAN + ["firm"], sort=False)
    by_plan = base.groupby(PLAN, sort=False)
    for group, col in [
        (by_child, "worst_auc"),
        (by_firm, "fpr"),
        (by_plan, "fa_any"),
        (by_plan, "threshold"),
    ]:
        vals = group[col]
        check_rows(
            vals.transform("max") - vals.transform("min") <= EPS,
            base,
            f"inconsistent repeated {col}",
        )
    check_rows(base.worst_auc <= base.auc + EPS, base, "worst_auc exceeds matched auc")
    # A negative's any-firmware alarm is a union, not a sum of independent events.
    union_bound = by_child.fpr.transform("sum")
    check_rows(
        (base.fpr <= base.fa_any + EPS) & (base.fa_any <= union_bound + EPS),
        base,
        "fa_any violates union bounds",
    )
    # For strict score > threshold, a detected child beats at least every
    # undetected negative. An undetected child loses to every detected negative.
    check_rows(
        ((base.tpr == 1) & (base.auc + base.fpr >= 1 - EPS))
        | ((base.tpr == 0) & (base.auc + base.fpr <= 1 + EPS)),
        base,
        "incompatible auc, tpr, fpr",
    )
    always = by_child.tpr.transform("min") == 1
    check_rows(
        (always & (base.worst_auc + base.fa_any >= 1 - EPS))
        | (~always & (base.worst_auc + base.fa_any <= 1 + EPS)),
        base,
        "incompatible worst_auc, tpr, fa_any",
    )
    return base, [main] + sorted(set(methods) - {main})


def collapse(base):
    """Average randomized selectors within owner. Never weight by seed count."""
    per_plan = base.groupby(PLAN)[["auc", "tpr"] + DIAG].mean()
    per_plan["worst_auc"] = (
        base.drop_duplicates(PLAN + ["child"]).groupby(PLAN).worst_auc.mean()
    )
    per_plan["fpr"] = base.drop_duplicates(PLAN + ["firm"]).groupby(PLAN).fpr.mean()
    per_plan["fa_any"] = base.groupby(PLAN).fa_any.first()
    own = per_plan.groupby(OWN)[METRICS + DIAG].mean()
    own["n_seeds"] = per_plan.groupby(OWN).size()
    return own.reset_index()


def descriptive_all(data):
    # Descriptive detail even outside the primary comparison. No omnibus average
    # over different budgets, firmware suites, child families, or stress tests.
    keys = CELL + ["scenario", "k", "child", "firm", "method"]
    grouped = data.groupby(keys + ["owner"])
    per_owner = grouped[METRICS + DIAG].mean()
    per_owner["n_seeds"] = grouped.size()
    group = per_owner.groupby(keys)
    out = group[METRICS + DIAG].mean()
    out["n_owners"] = group.size()
    out["min_seeds"] = group.n_seeds.min()
    out["max_seeds"] = group.n_seeds.max()
    return out.reset_index()


def contrasts(owners, methods, draws, rng_seed):
    """Draw complete owner vectors once per stratum, sharing draws across methods."""
    rng = np.random.default_rng(rng_seed)
    n_alt, n_met = len(methods) - 1, len(METRICS)
    total = np.zeros((draws, n_alt, n_met))
    overall = np.zeros((len(methods), n_met))
    effects, means, omit = [], [], []
    datasets = {}
    n_all = len(owners) // len(methods)

    def report(level, ds, arch, n, point, boot):
        info = dict(level=level, dataset=ds, arch=arch, n_owner_fits=n)
        for method, row in zip(methods, point):
            means.append(dict(**info, method=method, **dict(zip(METRICS, row))))
        ci = np.quantile(boot, [ALPHA / 2, 1 - ALPHA / 2], axis=0)
        if level == "overall":
            rank = [METRICS.index(m) for m in RANK_METRICS]
            observed = point[0] - point[1:]
            max_error = np.abs(boot[:, :, rank] - observed[:, rank]).max(axis=(1, 2))
            radius = np.quantile(max_error, 1 - ALPHA)
        for i, alt in enumerate(methods[1:]):
            for j, metric in enumerate(METRICS):
                high = metric not in {"fpr", "fa_any"}
                entry = dict(
                    **info,
                    main=methods[0],
                    comparator=alt,
                    metric=metric,
                    preferred="higher" if high else "lower",
                    main_mean=point[0, j],
                    comparator_mean=point[i + 1, j],
                    delta=point[0, j] - point[i + 1, j],
                    lo95=ci[0, i, j],
                    hi95=ci[1, i, j],
                )
                if level == "overall" and metric in RANK_METRICS:
                    entry.update(
                        family_lo=max(-1.0, observed[i, j] - radius),
                        family_hi=min(1.0, observed[i, j] + radius),
                    )
                effects.append(entry)

    for ds, frame in owners.groupby("dataset", sort=True):
        ds_boot, ds_point = np.zeros_like(total), np.zeros_like(overall)
        for arch, cell in frame.groupby("arch", sort=True):
            order = sorted(cell.owner.unique())
            index = pd.MultiIndex.from_product([order, methods], names=["owner", "method"])
            x = cell.set_index(["owner", "method"]).loc[index, METRICS].to_numpy()
            n = len(order)
            x = x.reshape(n, len(methods), n_met)
            paired = x[:, :1, :] - x[:, 1:, :]
            # Multinomial row counts implement sampling n owners with replacement.
            weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
            boot = (weights @ paired.reshape(n, -1) / n).reshape(total.shape)
            point = x.mean(axis=0)
            report("cell", ds, arch, n, point, boot)
            ds_boot += boot / len(ARCH)
            ds_point += point / len(ARCH)
        report("dataset", ds, "", len(frame) // len(methods), ds_point, ds_boot)
        datasets[ds] = ds_point
        total += ds_boot / owners.dataset.nunique()
        overall += ds_point / owners.dataset.nunique()
    report("overall", "", "", n_all, overall, total)
    for dropped in datasets:
        point = np.mean([p for ds, p in datasets.items() if ds != dropped], axis=0)
        for alt, row in zip(methods[1:], point[1:]):
            omit.append(
                dict(
                    omitted_dataset=dropped,
                    main=methods[0],
                    comparator=alt,
                    **dict(zip(METRICS, point[0] - row)),
                )
            )
    return pd.DataFrame(means), pd.DataFrame(effects), pd.DataFrame(omit)


def run(path, output, main="optimal_diff", draws=20000, rng_seed=20261229):
    path, output = Path(path), Path(output)
    require(draws >= 100 and rng_seed >= 0, "need >=100 draws and a nonnegative seed")
    data = read_input(path)
    return summarize(
        path, output, data, descriptive_all(data), len(data), main, draws, rng_seed
    )


def summarize(
    path, output, data, conditions, rows, main="optimal_diff", draws=20000, rng_seed=20261229
):
    """Estimate primary contrasts from pooled rows and retain per-condition summaries."""
    base, methods = validate_primary(data, main)
    own = collapse(base)
    means, effects, omit = contrasts(own, methods, draws, rng_seed)
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    manifest = dict(
        input_sha256=digest.hexdigest(),
        input_rows=rows,
        primary_rows=len(base),
        main=main,
        primary=dict(
            scenario="nominal",
            k=4,
            children=list(CHILD),
            arches=list(ARCH),
            firms=sorted(base.firm.unique()),
            rank_metrics=list(RANK_METRICS),
        ),
        roster=[
            dict(dataset=ds, arch=arch, owners=sorted(frame.owner.unique()))
            for (ds, arch), frame in base.groupby(CELL)
        ],
        seeds_per_method=own.groupby("method").n_seeds.first().to_dict(),
        bootstrap=dict(
            draws=draws,
            seed=rng_seed,
            alpha=ALPHA,
            unit="paired owner within fixed dataset x architecture",
            fixed="data, splits, shared negatives, shadows, firmware, selector seeds",
            multiplicity="centered max-absolute-error limits for both overall AUCs",
            comparisons=len(RANK_METRICS) * (len(methods) - 1),
        ),
        software=dict(numpy=np.__version__, pandas=pd.__version__),
    )
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "owners": own,
        "means": means,
        "effects": effects,
        "omit_dataset": omit,
        "conditions": conditions,
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.15g")
    (output / "audit.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--main", default="optimal_diff")
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261229)
    args = parser.parse_args()
    try:
        run(args.csv, args.output, args.main, args.draws, args.bootstrap_seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
