"""Build matched ROC curves and fixed-threshold rates for a 40 s replay.

Run python code/roc_data.py EXPERIMENT_DIR TARGET_CSV after analysis.
Each FPR occurs twice, first at the lower and then at the upper end of
its vertical segment. Preserve this order and join successive vertices
by straight lines. The fixed-threshold rates are separate averages and
need not form a point on the average ROC.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DATASETS = ("256", "319", "341", "507")
METHODS = ("akh", "fbi", "sac", "it", "optimal_diff")
PROFILES = {"nominal": 6, "offset": 6, "jitter": 6, "counter": 2}
VARIANTS = ("q4", "p30", "ft")
N = 24
GRID = np.repeat(np.arange(N + 1) / N, 2)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def area(y):
    return np.sum((y[..., 1:] + y[..., :-1]) * np.diff(GRID) / 2, axis=-1)


def matched(positive, negative, threshold):
    """Compare each variant to 24 controls under exactly the same profile."""
    p = positive[:, :, None]
    n = negative.T[None, :, :]
    higher = (n > p).sum(axis=-1, keepdims=True)
    tied = (n == p).sum(axis=-1, keepdims=True)
    # A tied block spans tied/N FPR. Each positive contributes one linear
    # ramp there. A positive without tied controls makes a vertical jump.
    offset = np.arange(N + 1) - higher
    ramp = np.clip(offset / np.maximum(1, tied), 0, 1)
    lower = np.where(tied > 0, ramp, offset > 0)
    upper = np.where(tied > 0, ramp, offset >= 0)
    curves = np.stack((lower, upper), axis=-1).reshape(*positive.shape, -1)
    auc = ((p > n) + 0.5 * (p == n)).mean(axis=-1)
    np.testing.assert_allclose(area(curves), auc, atol=1e-14, rtol=0)
    return np.r_[curves.mean(axis=(0, 1)), auc.mean(),
                 (negative > threshold).mean(), (positive > threshold).mean()]


def source_results(root, dataset):
    folder = root / "analysis"
    models = json.loads((root / "out" / dataset / "models.json").read_text("utf8"))
    selections = pd.read_csv(folder / f"{dataset}-selections.csv")
    plans = selections.loc[selections.k.eq(4) & selections.method.isin(METHODS)]
    check(plans.dataset.eq(int(dataset)).all(), "Incorrect dataset")
    sources = [i for i, m in enumerate(models)
               if m["role"] == "owner" and m["child"] == "orig"]
    check(len(sources) == 16 and len(plans) == 16 * 13, "Incomplete source roster")
    for src in sources:
        ref = models[src]
        arch = ref["arch"]
        same = [(i, m) for i, m in enumerate(models) if m["arch"] == arch]
        cal = [i for i, m in same if m["role"] == "cal"]
        neg = [i for i, m in same if m["role"] == "neg"]
        pos = [i for i, m in same if m["role"] == "owner" and
               m["i"] == ref["i"] and m["child"] in VARIANTS]
        check(len(cal) == 19 and len(neg) == N and
              sorted(models[i]["child"] for i in pos) == sorted(VARIANTS),
              "Invalid model roles")
        owner = plans.loc[plans.owner.eq(ref["tag"]) & plans.arch.eq(arch)]
        with np.load(folder / f"{dataset}-{src}-scores.npz", allow_pickle=False) as archive:
            for method in METHODS:
                rows = owner.loc[owner.method.eq(method)]
                seeds = [731] if method == "optimal_diff" else [731, 732, 733]
                check(sorted(rows.seed) == seeds, "Unexpected selector seeds")
                trials = {scenario: [] for scenario in PROFILES}
                for row in rows.itertuples():
                    check(row.key == f"{src}_4_{method}_{row.seed}", "Incorrect score key")
                    nominal = archive[row.key + "_nominal"]
                    threshold = nominal[cal].max()
                    for scenario, count in PROFILES.items():
                        score = nominal if scenario == "nominal" else archive[row.key + "_" + scenario]
                        check(score.shape == (len(models), count) and np.isfinite(score).all(),
                              "Invalid score matrix")
                        trials[scenario].append(matched(score[pos], score[neg], threshold))
                for scenario, values in trials.items():
                    yield method, scenario, np.mean(values, axis=0)


def export(root, target):
    results = {(m, s): [] for m in METHODS for s in PROFILES}
    for dataset in DATASETS:
        for method, scenario, values in source_results(root, dataset):
            results[method, scenario].append(values)
    frames = []
    for (method, scenario), rows in results.items():
        check(len(rows) == 64, "Expected 64 equally weighted sources")
        average = np.mean(rows, axis=0)
        curve = average[:-3]
        auc, fpr, tpr = average[-3:]
        check(curve[0] == 0 and curve[-1] == 1 and np.all(np.diff(curve) >= 0),
              "Invalid ROC endpoints or ordering")
        np.testing.assert_allclose(area(curve), auc, rtol=0, atol=1e-13)
        frames.append(pd.DataFrame(dict(method=method, scenario=scenario,
                                        fpr=GRID, tpr=curve, auc=auc,
                                        operating_fpr=fpr, operating_tpr=tpr)))
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(target, index=False, lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export(args.experiment, args.target)
