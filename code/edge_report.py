"""Read-only agreement checks and one row per checkpoint for the CPU benchmark."""

import sys, json
from pathlib import Path
import numpy as np
import pandas as pd


def run(p):
    rows = []
    for f in sorted((p / "edge").glob("*/*/summary.json")):
        d = json.loads(f.read_text(encoding="utf8"))
        ds = f.parent.parent.name
        z = np.load(f.parent / "observations.npz")
        m = json.loads((p / "out" / ds / "models.json").read_text())
        src = next(i for i, v in enumerate(m) if v["tag"] == d["owner"])
        j = next(i for i, v in enumerate(m) if v["tag"] == d["tag"])
        with np.load(p / "analysis" / f"{ds}-{src}-scores.npz") as archive:
            for key, method in [
                ("optimal_diff", "contrast_diff"),
                ("optimal_global", "margin_global"),
            ]:
                target = archive[f"{src}_4_{key}_731_nominal"][j]
                assert np.array_equal(target, z[method + "_score_matrix"].max(-1))
        row = dict(
            dataset=ds,
            arch=d["arch"],
            tag=d["tag"],
            status=d["status"],
            kilobytes=d["script_bytes"] / 1024,
            **d["cost"],
        )
        for backend in ["eager", "script"]:
            ns = z[backend + "_window_ns"]
            assert ns.size == 1600
            row.update(
                {
                    backend + "_med": np.median(ns) / 1000,
                    backend + "_p95": np.percentile(ns, 95) / 1000,
                    backend + "_max": ns.max() / 1000,
                    backend
                    + "_raw_errors": int((z[backend + "_raw"][0] != z["reference_raw"]).sum()),
                    backend
                    + "_report_errors": int(
                        (z[backend + "_published"][0] != z["reference_published"]).sum()
                    ),
                }
            )
            assert np.isclose(row[backend + "_p95"], d["window"][backend]["p95_us"])
        for key in [
            "cpp_vote1",
            "cpp_vote3",
            "cpp_vote5",
            "cpp_contrast_diff",
            "cpp_margin_global",
        ]:
            row[key] = d["operations"][key]["median_us"]
            row[key + "_p95"] = d["operations"][key]["p95_us"]
        rows.append(row)
    df = pd.DataFrame(rows)
    assert len(df) == 16
    (p / "summary").mkdir(exist_ok=True)
    df.to_csv(p / "summary/edge.csv", index=False)
    print(
        df[
            [
                "dataset",
                "tag",
                "status",
                "script_med",
                "script_p95",
                "script_max",
                "cpp_vote5",
                "cpp_contrast_diff",
                "kilobytes",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(df.select_dtypes("number").agg(["min", "median", "max"]).T.round(4))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
