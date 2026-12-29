"""Compute utility and reporting perturbation summaries for plotting."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

SOURCE = ["dataset", "arch", "owner"]
TRIAL = SOURCE + ["method", "seed"]
METHODS = ["akh", "fbi", "sac", "it", "optimal_diff"]
CHILDREN = ["orig", "q8", "q4", "ft", "p30", "p50", "n10", "distill"]
CORE = ["q4", "p30", "ft"]
SCENARIOS = {"nominal": 6, "offset": 6, "jitter": 6, "counter": 2}
METRICS = ["auc", "tpr", "fpr"]
NAMES = {
    "319": "MHEALTH", "341": "HAPT", "256": "DSADS", "507": "WISDM",
    "orig": "Source", "q4": "4-bit weights", "q8": "8-bit weights",
    "ft": "Fine-tuning", "n10": "Weight noise", "p30": "30% pruning",
    "p50": "50% pruning", "distill": "Distillation",
    "akh": "AKH", "fbi": "FBI", "sac": "SAC", "it": "IT",
    "optimal_diff": "WearTrace", "mean": "Mean", "random": "Random",
    # evaluate.py swaps phase for library rows 1,3,... before query selection.
    "offset": "10° sensor rotation", "jitter": "Row-based phase swap",
    "counter": "Counter filter",
}

def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(root, methods, distill_scenario, distill_child):
    cols = TRIAL + ["k", "child", "firm", "scenario", "worst_auc", "threshold"] + METRICS
    keep_methods = set(methods) | {"optimal_diff"}
    keep_scenarios = set(SCENARIOS) | {distill_scenario}
    chunks = pd.read_csv(root / "screen.csv", usecols=cols, chunksize=120000,
                         dtype={c: str for c in TRIAL + ["firm", "scenario", "child"]},
                         keep_default_na=False)
    data = pd.concat([x.loc[(x.k == 4) & x.method.isin(keep_methods)
                            & x.scenario.isin(keep_scenarios) & x.arch.isin(["cnn", "res"])
                            & x.child.isin(CHILDREN + [distill_child])].copy()
                      for x in chunks], ignore_index=True)
    check(not data.duplicated(TRIAL + ["scenario", "child", "firm"]).any(),
          "duplicate observations for an owner, seed, child and firmware")
    numeric = METRICS + ["worst_auc", "threshold"]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="raise")
    check(np.isfinite(data[numeric]).all().all(), "invalid score or calibration threshold")
    check(data.tpr.isin([0, 1]).all(), "tpr must be binary before aggregation")
    for col in METRICS + ["worst_auc"]:
        check(data[col].between(0, 1).all(), f"{col} must be a proportion")
    check((data.worst_auc <= data.auc + 1e-7).all(), "worst-pair AUC exceeds matched AUC")
    source = data[(data.scenario == "nominal") & (data.method == "optimal_diff")
                  & (data.child == "q4")][SOURCE].drop_duplicates()
    check(source.dataset.nunique() == 4 and source[SOURCE[:2]].drop_duplicates().shape[0] == 8,
          "expected four datasets, each with cnn and res source models")
    check(source.owner.str.endswith("_orig").all(), "expected source model tags ending in _orig")
    util_cols = ["dataset", "arch", "model", "role", "child", "macro"]
    utility = pd.concat([pd.read_csv(root / "analysis" / (ds + "-utility.csv"),
                                     usecols=util_cols, dtype={"dataset": str})
                         for ds in sorted(source.dataset.unique())], ignore_index=True)
    return data, source, utility


def roster(df):
    return set(df[SOURCE].itertuples(index=False, name=None))


def replace_student(pts, path):
    """Cross-check the original source-architecture comparison before substitution."""
    students = pd.read_csv(path, dtype={c: str for c in TRIAL}, keep_default_na=False)
    check(set(TRIAL + ["src_auc", "sep_auc"]).issubset(students.columns),
          "expected code/numerics.py student scores with src_auc and sep_auc")
    # code/numerics.py collects only k=4. Also support explicit budget fields.
    if "k" in students:
        students = students[students.k == 4]
    students = students.loc[students.method == "optimal_diff", TRIAL + ["src_auc", "sep_auc"]]
    check(not students.duplicated(TRIAL).any(), "duplicate student/seed comparison")
    paired = pts.merge(students, on=TRIAL, how="outer", indicator=True,
                       validate="one_to_one")
    check(paired["_merge"].eq("both").all(),
          "student scores do not match the dataset, source architecture, owner, method and seed")
    for key in ["src_auc", "sep_auc"]:
        paired[key] = pd.to_numeric(paired[key], errors="raise")
        check(paired[key].between(0, 1).all(), f"invalid {key}")
    check(np.allclose(paired.src_auc, paired.auc, rtol=0, atol=1e-10),
          "student src_auc differs from the mean of the six matched source comparisons")
    paired["auc"] = paired.sep_auc
    paired["negative_arch"] = "sep"
    return paired[pts.columns]


def utility_points(data, source, utility, distill_scenario, distill_child, student_scores=None):
    # Distilled models use the source's tag prefix even when the student is separable.
    chosen = data[data.method == "optimal_diff"]
    parts = []
    for child in CHILDREN:
        scenario = distill_scenario if child == "distill" else "nominal"
        key = distill_child if child == "distill" else child
        subset = chosen[(chosen.scenario == scenario) & (chosen.child == key)]
        check(roster(subset) == roster(source), f"incomplete source roster for {scenario}/{key}")
        check(subset.firm.nunique() == 6 and subset.groupby(SOURCE).size().eq(6).all()
              and subset.groupby(SOURCE).seed.nunique().eq(1).all(),
              f"{scenario}/{key} must have six configurations and one selector seed")
        check(subset.groupby(SOURCE).worst_auc.nunique().eq(1).all(),
              "inconsistent worst_auc copies across firmware")
        # numerics.py rank() averages within matched configurations. Applying
        # sep_auc only to a worst-pair plot would mix incompatible estimands.
        pts = subset.groupby(TRIAL, as_index=False).auc.mean()
        pts["negative_arch"] = pts.arch
        if child == "distill" and student_scores is not None:
            check((scenario, key) == ("nominal", "distill"),
                  "numeric/students.csv is defined only for nominal/distill")
            pts = replace_student(pts, student_scores)
        pts["child"] = child
        pts["model"] = pts.owner.str.removesuffix("_orig") + "_" + child
        parts.append(pts)
    points = pd.concat(parts, ignore_index=True)
    utility = utility[utility.role == "owner"].drop(columns="role")
    points = points.merge(utility, on=["dataset", "arch", "child", "model"], how="left",
                          validate="one_to_one")
    check(points.macro.between(0, 1).all(), "missing model utility or invalid macro recall")
    return points.sort_values(["child"] + SOURCE)


def robustness(data, source, methods):
    use = data[data.method.isin(methods) & data.child.isin(CORE)
               & data.scenario.isin(SCENARIOS)].copy()
    check(use.groupby(TRIAL).threshold.nunique().eq(1).all(),
          "stress runs must use the nominal calibration threshold")
    for method in methods:
        part = use[use.method == method]
        check(roster(part) == roster(source), f"incomplete source roster for {method}")
        counts = part.groupby(SOURCE).seed.nunique()
        check(counts.nunique() == 1 and counts.iloc[0] in (1, 3), "inconsistent selector seeds")
        trials = len(source) * counts.iloc[0]
        for s, n_firm in SCENARIOS.items():
            z = part[part.scenario == s]
            trial_n = z.groupby(TRIAL).size()
            check(len(trial_n) == trials and z.firm.nunique() == n_firm
                  and trial_n.eq(n_firm * len(CORE)).all(),
                  f"unpaired trial or incomplete child x firmware grid for {method}/{s}")
    keys = TRIAL + ["scenario"]
    check(use.groupby(keys + ["firm"]).fpr.nunique().eq(1).all(),
          "negative alarm rates must agree across child rows")
    per_seed = use.groupby(keys)[["auc", "tpr"]].mean()
    per_seed["fpr"] = use.drop_duplicates(keys + ["firm"]).groupby(keys).fpr.mean()
    # Pair the scenario with the same source and selector before any aggregation.
    ref = per_seed.xs("nominal", level="scenario").reset_index()
    paired = per_seed.reset_index().merge(ref, on=TRIAL, validate="many_to_one",
                                           suffixes=("", "_nominal"))
    for metric in METRICS:
        paired[metric] = 100 * (paired[metric] - paired[metric + "_nominal"])
    by_owner = paired.groupby(SOURCE + ["method", "scenario"])[METRICS].mean()
    by_cell = by_owner.groupby(["dataset", "arch", "method", "scenario"]).mean()
    return by_cell.groupby(["method", "scenario"]).mean()


def export_values(folder, points, delta, methods, names):
    points.to_csv(folder / "utility_attribution.csv", index=False)
    delta.loc[delta.index.get_level_values("method").isin(methods)].to_csv(
        folder / "firmware_stress_pp.csv")
    config = dict(format="matched-auroc-v1", methods=methods, labels=names, k=4,
                  point_method="optimal_diff", stress_children=CORE,
                  stress_units="stress minus nominal, percentage points",
                  jitter="phase swap on zero-based odd library rows before selection")
    (folder / "stress_figure_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")



if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True, parents=True)
    data, source, utility = load(root, METHODS, "nominal", "distill")
    pts = utility_points(data, source, utility, "nominal", "distill",
                         root / "numeric" / "students.csv")
    delta = robustness(data, source, METHODS)
    export_values(out, pts, delta, METHODS, NAMES)
