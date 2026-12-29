"""Sequentially execute the screening estimator with bounded memory. No new model fits."""

import os

for k in ["MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[k] = "1"
import sys, gc, time, shutil
from pathlib import Path
import stats
import pandas as pd
from evaluate import evaluate_one, selftest

D = ["256", "319", "341", "507"]
from integrity import STUDY, check_panel as confirm


def panel(base):
    confirm(base)
    selftest()
    a = base / "analysis"
    a.mkdir(exist_ok=True)
    for d in D:
        p = a / (d + "-screen.csv")
        if p.exists():
            continue
        t = time.monotonic()
        df = evaluate_one(base / "out" / d, a, True)
        print(d, len(df), "rows", time.monotonic() - t, "sec")
        df.to_csv(p.with_suffix(".part"), index=False)
        p.with_suffix(".part").rename(p)
        del df
        gc.collect()
    path = base / "screen.csv"
    if not path.exists():
        part = path.with_suffix("." + str(time.time_ns()) + ".part")
        with part.open("xb") as f:
            for i, d in enumerate(D):
                with (a / (d + "-screen.csv")).open("rb") as inp:
                    if i:
                        inp.readline()
                    shutil.copyfileobj(inp, f)
        part.rename(path)


def analysis(base):
    confirm(base)
    with (base / "screen.csv").open("rb") as combined:
        first = combined.readline()
        for d in D:
            with (base / "analysis" / (d + "-screen.csv")).open("rb") as part:
                assert part.readline() == first
                for chunk in iter(lambda: part.read(1024 * 1024), b""):
                    assert combined.read(len(chunk)) == chunk
        assert combined.read(1) == b""
    # All grouping in descriptive_all includes dataset. Validate and reduce
    # each disjoint dataset once, then bootstrap all nominal primary rows.
    a = base / "analysis"
    ps = []
    ds = []
    n = 0
    for d in D:
        frame = stats.read_input(a / (d + "-screen.csv"))
        assert set(frame.dataset) == {d}
        n += len(frame)
        ds.append(stats.descriptive_all(frame))
        ps.append(frame.query('scenario=="nominal" & k==4 & child in ["q4","p30","ft"]').copy())
        del frame
        gc.collect()
    assert n == STUDY["rows"]
    out = stats.summarize(
        base / "screen.csv",
        base / "stats",
        pd.concat(ps, ignore_index=True),
        pd.concat(ds, ignore_index=True),
        n,
    )
    print(
        out["means"]
        .query('level=="overall"')
        .sort_values("auc", ascending=False)
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    base = Path(sys.argv[1])
    if "--stats-only" not in sys.argv:
        panel(base)
    analysis(base)
