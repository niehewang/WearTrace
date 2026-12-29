"""Single-threaded replay. One distinct file per measurement."""

import csv, sys
from pathlib import Path
import edge

p = Path(sys.argv[1])
for d in ["256", "319", "341", "507"]:
    with (p / "analysis" / f"{d}-selections.csv").open(newline="") as f:
        sel = list(csv.DictReader(f))
    for a in ["cnn", "res"]:
        owner = a + "_owner0_orig"
        (pick,) = [
            r
            for r in sel
            if r["owner"] == owner and r["method"] == "optimal_diff" and r["k"] == "4"
        ]
        for child in ("orig", "ft"):
            tag = a + "_owner0_" + child
            dest = p / "edge" / d / tag
            if (dest / "summary.json").exists():
                continue
            print("Starting", d, tag, pick["clips"], flush=True)
            args = edge.parser().parse_args(
                [
                    str(p / "out" / d),
                    "--weights",
                    str(p / "weights" / d / (tag + ".pt")),
                    "--tag",
                    tag,
                    "--owner",
                    owner,
                    "--indices",
                    pick["clips"].replace(" ", ","),
                    "--cpp",
                    "--output",
                    str(dest),
                ]
            )
            report = edge.run(args)
            print("Status", report["status"], flush=True)
            assert report["status"] in ("EXACT", "DECISION_MISMATCH")
