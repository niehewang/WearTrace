"""Recompute the 40 s comparisons from per-source summaries on a CPU."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from stats import METRICS, contrasts

def read(stem):
    return pd.read_csv(ROOT / "results" / (stem + ".csv"), float_precision="round_trip")

def check(ok, message):
    if not ok:
        raise ValueError(message)

def main():
    df = read("owners")
    key = ["dataset", "arch", "owner", "method"]
    check(len(df) == 64 * 51 and not df.duplicated(key).any(), "source/method panel")
    check(df[METRICS].notna().all().all() and df[METRICS].ge(0).all().all()
          and df[METRICS].le(1).all().all(), "out-of-range metric")
    check(len(df.groupby(key[:2])) == 8 and (df.groupby(key[:2]).owner.nunique() == 8).all(),
          "eight fits in each of eight strata")
    check((df.groupby(key[:3]).method.nunique() == 51).all(), "incomplete pairs")
    main_method = "optimal_diff"
    methods = [main_method] + sorted(set(df.method) - {main_method})
    check(len(methods) == 51, "method set")
    means, contrasts_df, omit = contrasts(df, methods, 20_000, 20261229)
    summary = means.loc[means.level == "overall"].set_index("method")
    diff = contrasts_df.loc[(contrasts_df.level == "overall") & (contrasts_df.metric == "auc")]
    keep = [main_method, "akh", "fbi", "sac", "it", "mean", "signedmean_diff", "margin_diff"]
    print(summary.loc[keep, METRICS].round(6).to_string())
    np.testing.assert_allclose(summary.loc[keep, "auc"],
                               [.9709, .6359, .7283, .5997, .6540, .8862, .9635, .9766],
                               rtol=0, atol=5.001e-5)
    np.testing.assert_allclose(summary.loc[main_method, ["tpr", "fa_any"]].astype(float),
                               [829/1152, 52/1536], rtol=0, atol=1e-12)
    fbi = diff.loc[diff.comparator == "fbi"].iloc[0]
    ci = [fbi.delta, fbi.lo95, fbi.hi95, fbi.family_lo, fbi.family_hi]
    np.testing.assert_allclose(ci, [.2426,.2093,.2746,.1726,.3126], rtol=0, atol=5.001e-5)
    print("Paired gain vs FBI, percentile limits and simultaneous limits", np.round(ci, 5))
    check(len(omit) == 4 * 50, "leave-one-corpus-out results")
    utility = read("utility_attribution")
    check(len(utility) == 512 and not utility.duplicated(key[:3]+["child"]).any(), "utility panel")
    np.testing.assert_allclose(utility.loc[utility.child=="distill","auc"].mean(), .5858,
                               rtol=0, atol=5.001e-5)
    design = read("design").query("k == 4")
    check(len(design) == 64 and (design.test_gap > 0).sum() == 33, "held-out separation")
    check((design.margin <= np.floor(design.upper)).all(), "infeasible selection gap")
    cert = read("stability")
    check(cert.edits.tolist() == list(range(65)), "edit budgets")
    for m in ["tp", "tn"]:
        check(cert[m].is_monotonic_decreasing and (cert[m] >= cert["simple"+m]-1e-12).all(),
              "position-specific guarantee")
    np.testing.assert_allclose(cert.loc[8, ["tp","tn"]], [.5260,.8954], atol=5.001e-5, rtol=0)
    stress = read("firmware_stress_pp").set_index(["method","scenario"])
    check(len(stress) == 20 and stress.index.is_unique, "firmware scenarios")
    np.testing.assert_allclose(stress.loc[(main_method,"offset")].values, [-4.3855,-17.8819,3.7218],
                               rtol=0, atol=5.001e-5)
    print("Verified all summary checks.")

if __name__ == "__main__":
    main()
