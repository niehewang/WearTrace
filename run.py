"""WearTrace experiments for wearable activity classifiers."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))
CONFIG = ROOT / "configs" / "config.json"


def execute(script, *args):
    subprocess.run([sys.executable, "-B", "-u", script, *args], check=True)


def download(data):
    """Fetch the unmodified UCI ZIP files and verify them before use."""
    from urllib.request import urlopen
    from integrity import STUDY, digest, need

    data.mkdir(parents=True, exist_ok=True)
    for key, src in STUDY["source"].items():
        dst = data / (key + ".zip")
        if dst.exists():
            need(digest(dst) == src["sha256"], "Unexpected existing file " + dst.name)
            print("Verified", dst.name)
            continue
        print("Downloading", src["url"], flush=True)
        temp = None
        try:
            with urlopen(src["url"], timeout=120) as stream, tempfile.NamedTemporaryFile(
                dir=data, delete=False
            ) as f:
                temp = Path(f.name)
                shutil.copyfileobj(stream, f)
            need(
                temp.stat().st_size == src["bytes"] and digest(temp) == src["sha256"],
                "Unexpected UCI download " + key,
            )
            temp.replace(dst)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def prepare(data, base):
    from integrity import STUDY, digest, need, config_digest, check_inputs
    from preprocess import read_dataset, write_dataset

    need(config_digest(CONFIG) == STUDY["config_sha256"], "Configuration")
    for key, src in STUDY["source"].items():
        need(digest(data / (key + ".zip")) == src["sha256"], "UCI input " + key)
    base.mkdir(parents=True, exist_ok=True)
    folder = base / "input"
    target = folder / "inputs"
    folder.mkdir()
    shutil.copyfile(CONFIG, folder / "config.json")
    for key, src in STUDY["source"].items():
        arrays, report = read_dataset(data, int(key), resample=key == "507")
        write_dataset(target, arrays, report)
        if key == "507":
            for ext in (".json", ".npz"):
                (target / ("507r" + ext)).rename(target / (key + ext))
        (target / (key + "-source.json")).write_text(json.dumps(src, indent=2), encoding="utf8")
        print("Prepared", key, report["kept"], flush=True)
        del arrays, report
    check_inputs(folder)
    execute(CODE / "crosscheck.py", base, "--inputs-only")


def train_models(base):
    """Train all roles and retain a subset for CPU inference measurements."""
    os.environ.update(
        CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1"
    )
    import numpy as np
    import torch
    from integrity import check_inputs, check_panel, need
    from harness import run_tests
    from models import partition
    from train import record

    inputs = base / "input"
    check_inputs(inputs)
    need(torch.cuda.is_available(), "Training requires a CUDA device")
    need(torch.cuda.device_count() == 1, "Select one GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(2)
    output = base / "out"
    output.mkdir()
    config = json.loads((inputs / "config.json").read_text())
    for d in config["datasets"]:
        cfg = dict(config, datasets=[d])
        if d == "507":
            cfg["epochs"] = config["watch_epochs"]
        run_tests()
        with np.load(inputs / "inputs" / (d + ".npz"), allow_pickle=False) as data:
            samples = partition(data, d, cfg["salt"])
        record(d, output, samples, cfg)
        weights = base / "weights" / d
        weights.mkdir(parents=True)
        for arch in ("cnn", "res"):
            for child in ("orig", "ft"):
                name = arch + "_owner0_" + child + ".pt"
                shutil.copyfile(output / d / name, weights / name)
        del samples
    check_panel(base)


def run():
    if not __debug__:
        raise SystemExit("Assertions are required. Run Python without optimization.")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("test", help="Run synthetic CPU tests without any data")
    sub.add_parser("test-edge", help="Exercise CPU inference and native scoring")
    sub.add_parser("download", help="Fetch four UCI ZIP files").add_argument("data", type=Path)
    for command, description in (
        ("prepare", "Verify and preprocess the four ZIP files"),
        ("overlap", "Check repeated source and cross-split data"),
        ("train", "Train activity classifiers and record decisions on one GPU"),
        ("analyse", "Select clips, score the response panel and compute statistics"),
        ("verify", "Recalculate the nominal 40 s panel independently"),
        ("benchmark", "Time CPU replay and check decisions"),
        ("figure-data", "Export selected traces and quantitative figure data locally"),
    ):
        p = sub.add_parser(command, help=description)
        if command in ("prepare", "overlap"):
            p.add_argument("data", type=Path)
        p.add_argument("experiment", type=Path)
        if command == "verify":
            p.add_argument(
                "--report", type=Path, help="Create a new directory for the verified rows"
            )
    args = parser.parse_args()
    cmd = args.command
    if cmd == "test":
        for name in ("preprocess", "baselines", "solver", "stats", "bounds"):
            execute(ROOT / "tests" / ("test_" + name + ".py"))
        execute(CODE / "crosscheck.py", "--selftest")
        execute(CODE / "numerics.py")
        return
    if cmd == "test-edge":
        execute(ROOT / "tests" / "test_edge.py")
        return
    if cmd == "download":
        download(args.data)
        return
    base = args.experiment.resolve()
    if cmd == "prepare":
        prepare(args.data, base)
    elif cmd == "overlap":
        execute(CODE / "overlap_check.py", "--data", args.data, "--inputs", base / "input")
    elif cmd == "train":
        train_models(base)
    elif cmd == "analyse":
        for stage in (
            "panel",
            "numerics",
            "ceiling",
            "bridge",
            "utility_audit",
            "check_utility",
            "report",
        ):
            execute(CODE / (stage + ".py"), base)
    elif cmd == "verify":
        options = ["--report", args.report] if args.report else []
        execute(CODE / "crosscheck.py", base, *options)
    elif cmd == "benchmark":
        execute(CODE / "edge_batch.py", base)
        execute(CODE / "edge_report.py", base)
    elif cmd == "figure-data":
        execute(CODE / "figure_data.py", base, base / "figure-data")


if __name__ == "__main__":
    run()
