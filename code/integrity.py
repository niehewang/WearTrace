"""Validate the configuration, numerical tensors and inference outputs."""

import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_digest(path):
    # Key order controls role indices and therefore model seeds.
    data = json.loads(path.read_text(encoding="utf-8"))
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def array_digest(path):
    """Bind field names, shapes, dtypes and exact values independent of ZIP encoding."""
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        for name in sorted(z.files):
            a = z[name]
            header = json.dumps([name, a.dtype.str, a.shape], separators=(",", ":"))
            h.update(header.encode() + b"\n")
            h.update(a.tobytes(order="C"))
    return h.hexdigest()


def need(ok, why):
    if not ok:
        raise ValueError(why)


HOME = Path(__file__).resolve().parents[1]
STUDY = json.loads((HOME / "configs" / "study.json").read_text("utf8"))


def check_inputs(folder):
    need(config_digest(folder / "config.json") == STUDY["config_sha256"], "Configuration")
    for d, src in STUDY["source"].items():
        directory = folder / "inputs"
        meta = json.loads((directory / (d + ".json")).read_text("utf8"))
        origin = json.loads((directory / (d + "-source.json")).read_text("utf8"))
        path = directory / (d + ".npz")
        need(
            src["sha256"] == meta["sha256"] == origin["sha256"]
            and meta["npz_sha256"] == digest(path),
            "Data record " + d,
        )
        need(array_digest(path) == STUDY["arrays_sha256"][d], "Numeric fields " + d)


def check_panel(base):
    check_inputs(base / "input")
    for d in STUDY["source"]:
        sub = base / "out" / d
        ledger = json.loads((sub / "complete.json").read_text())
        need(
            set(ledger) == {"meta.json", "models.json", "labels.npz", "replay.npz"},
            "Outputs " + d,
        )
        for name, value in ledger.items():
            need(digest(sub / name) == value, "Output " + d + "/" + name)
        need(len(json.loads((sub / "models.json").read_text())) == 310, "Model count " + d)
