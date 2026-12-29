"""Single-thread CPU replay benchmark.

One invocation measures one student or registered model on a fixed set of clips.
Weights and prediction arrays are checked against their recorded digests.
"""

from __future__ import annotations

import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"

from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns as clock

import numpy as np
import torch

if __package__:
    from . import models
else:
    import models


WIDTHS = (1, 3, 5)
PHASES = (0, 1)  # 0 ms, 200 ms
FIRMWARES = [(p, w) for w in WIDTHS for p in PHASES]
NATIVE = 20
DISCARD = 4
PUBLIC = NATIVE - DISCARD
SOURCE = ("meta.json", "models.json", "replay.npz", "labels.npz")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def configure():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "CPU threads")
    torch.manual_seed(1)


def cpu_name():
    return platform.processor() or platform.machine()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def parse_indices(arg):
    """An explicit JSON integer vector, JSON vector file, or comma-separated vector."""
    if arg.endswith(".json"):
        value = load_json(Path(arg))
    else:
        value = json.loads(arg if arg.lstrip().startswith("[") else "[" + arg + "]")
    require(isinstance(value, list) and len(value) > 0, "empty selection")
    require(all(type(i) is int and i >= 0 for i in value), "expected nonnegative integers")
    require(len(set(value)) == len(value), "duplicate replay index")
    return np.asarray(value, dtype=np.int64)


class Vote:
    """Recent-first plurality. The counter ties resolve to the latest occurrence."""

    def __init__(self, width):
        require(width in WIDTHS, "width")
        self.width = width
        self.ring = []
        self.seen = 0

    def push(self, label):
        self.seen += 1
        self.ring.insert(0, int(label))
        if len(self.ring) > self.width:
            self.ring.pop()
        if self.seen <= DISCARD:
            return None
        return max(self.ring, key=self.ring.count)


def consume(row, width):
    vote = Vote(width)
    return [y for x in row if (y := vote.push(x)) is not None]


def publish(raw):
    """[clip,phase,20] -> [6,clip,16]. Reset state at each clip."""
    return np.asarray(
        [[consume(row[p], w) for row in raw] for p, w in FIRMWARES], dtype=np.int8
    )


def reference(raw):
    """Independent offline definition for one or more model rows.

    This implementation compares all lags in reverse chronological order,
    matching the vectorized publication order in margin.publish.
    """
    streams = []
    for p, w in FIRMWARES:
        a = raw[:, :, p]  # [M,K,20]
        history = np.stack([a[..., DISCARD - j : NATIVE - j] for j in range(w)], axis=-1)
        counts = (history[..., :, None] == history[..., None, :]).sum(axis=-1)
        streams.append(np.take_along_axis(history, counts.argmax(-1)[..., None], -1)[..., 0])
    return np.stack(streams, axis=1)


def contrast_table(owner, peers, n_classes):
    """Dense per-tick table for exact, integer-scaled global contrast.

    owner [6,K,16], peers [P,6,K,16]. Return [K*16,6,C] int16.
    """
    n = len(peers)
    require(0 < n < 32768 and n * owner[0].size < 2**31, "contrast score range")
    require(owner.shape == peers.shape[1:] and owner.shape[0] == 6, "template shape")
    codes = np.arange(n_classes)
    table = n * (owner[..., None] == codes).astype(np.int32)
    for peer in peers:
        table -= peer[..., None] == codes
    return np.ascontiguousarray(
        table.transpose(1, 2, 0, 3).reshape(-1, 6, n_classes), dtype=np.int16
    )


def direct_scores(row, owner, peers):
    same = (owner == row).sum((-1, -2))
    return len(peers) * same - (peers == row).sum((0, 2, 3))


def match(row, table):
    values = row.ravel()
    return table[np.arange(len(values)), :, values].sum(0)


def margin_radius(owner, shadows):
    # One radius per global firmware. Sum the selected clips before maximizing
    # over shadows, to avoid combining a different child at each clip.
    require(len(shadows) > 0 and owner.shape == shadows.shape[1:], "margin shadow shape")
    return np.ascontiguousarray((shadows != owner).sum((-1, -2)).max(0), dtype=np.int32)


def margin_scores(row, owner, radius):
    return radius - (owner != row).sum((-1, -2))


CPP = r"""
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
// A five-byte history, updated once per incoming tick. No heap allocations.
API void vote20(const signed char* input, int w, signed char* output) {
    signed char h[5] = {};
    for (int t=0; t<20; ++t) {
        for (int j=w-1; j>0; --j) h[j]=h[j-1];
        h[0]=input[t];
        if (t<4) continue;
        int best=-1;
        for (int i=0; i<w; ++i) {
            int count=0;
            for (int j=0; j<w; ++j) count += h[i]==h[j];
            if (count>best) {best=count; output[t-4]=h[i];}
        }
    }
}
// Keep the six totals throughout all clips. No per-clip template optimization.
static int best6(const int* score) {
    int maximum = score[0];
    for (int g=1; g<6; ++g) if (score[g]>maximum) maximum=score[g];
    return maximum;
}
API int contrast6(const signed char* labels, const short* table, int ticks, int classes,
                   int* score) {
    for (int g=0; g<6; ++g) score[g]=0;
    for (int t=0; t<ticks; ++t)
        for (int g=0; g<6; ++g)
            score[g]+=table[(t*6+g)*classes+int(labels[t])];
    return best6(score);
}
API int margin6(const signed char* labels, const signed char* owner, const int* radius,
                 int ticks, int* score) {
    for (int g=0; g<6; ++g) score[g]=radius[g];
    for (int t=0; t<ticks; ++t)
        for (int g=0; g<6; ++g)
            score[g]-=(owner[g*ticks+t]!=labels[t]);
    return best6(score);
}
"""


@contextmanager
def compiled():
    """Compile the embedded, fixed source in an isolated temporary directory."""
    with TemporaryDirectory(prefix="edge-") as tmp:
        env = os.environ.copy()
        source = Path(tmp, "stream.cpp")
        source.write_text(CPP, encoding="ascii")
        cl = shutil.which("cl.exe") if os.name == "nt" else None
        if cl:
            dll = Path(tmp, "stream.dll")
            compiler = Path(cl).resolve()
            if "LIB" not in env:
                sdk = Path(os.environ["ProgramFiles(x86)"], "Windows Kits/10/Lib")
                last = max(
                    (v for v in sdk.iterdir() if (v / "um/x64/kernel32.lib").exists()),
                    key=lambda v: tuple(map(int, v.name.split("."))),
                )
                env["LIB"] = os.pathsep.join(
                    map(
                        str,
                        (compiler.parents[3] / "lib/x64", last / "um/x64", last / "ucrt/x64"),
                    )
                )
            cmd = [cl, "/O2", "/LD", "/MD", "/EHsc", "stream.cpp", "/Fe:stream.dll"]
        else:
            exe = shutil.which("g++") or shutil.which("clang++")
            require(exe is not None, "no C++ compiler")
            dll = Path(tmp, "stream.dll" if os.name == "nt" else "stream.so")
            cmd = [exe, "-O2", "-shared", "-fPIC", "-std=c++11", "stream.cpp", "-o", dll.name]
        p = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True)
        if p.returncode:
            raise RuntimeError((p.stdout + p.stderr).decode(errors="replace"))
        lib = ct.CDLL(str(dll))
        try:
            lib.vote20.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p]
            lib.vote20.restype = None
            lib.contrast6.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
            lib.contrast6.restype = ct.c_int
            lib.margin6.argtypes = [
                ct.c_void_p,
                ct.c_void_p,
                ct.c_void_p,
                ct.c_int,
                ct.c_void_p,
            ]
            lib.margin6.restype = ct.c_int
            info = dict(
                compiler=Path(cmd[0]).name,
                flags=cmd[1:],
                code_sha256=sha(source),
                dll_bytes=dll.stat().st_size,
                build_sha256=sha(dll),
            )
            yield lib, info
        finally:
            if os.name == "nt":
                import _ctypes

                _ctypes.FreeLibrary(lib._handle)


def cpp_vote(lib, row, width):
    require(
        width in WIDTHS
        and row.dtype == np.int8
        and row.shape == (20,)
        and row.flags.c_contiguous,
        "bad vote buffer",
    )
    dest = np.empty(16, np.int8)
    args = (row.ctypes.data, width, dest.ctypes.data)
    return lambda: lib.vote20(*args), dest


def cpp_match(lib, row, table):
    require(
        row.dtype == np.int8
        and row.flags.c_contiguous
        and table.dtype == np.int16
        and table.flags.c_contiguous
        and table.shape[:2] == (row.size, 6)
        and 0 <= row.min()
        and row.max() < table.shape[2]
        and table.size < 2**31,
        "bad lookup buffer",
    )
    dest = np.empty(6, np.int32)
    args = (row.ctypes.data, table.ctypes.data, row.size, table.shape[2], dest.ctypes.data)
    return lambda: lib.contrast6(*args), dest


def cpp_margin(lib, row, owner, radius):
    require(
        row.dtype == owner.dtype == np.int8
        and row.flags.c_contiguous
        and owner.flags.c_contiguous
        and owner.shape == (6,) + row.shape
        and radius.shape == (6,)
        and radius.dtype == np.int32
        and radius.flags.c_contiguous
        and owner.size < 2**31,
        "bad margin buffer",
    )
    dest = np.empty(6, np.int32)
    args = (row.ctypes.data, owner.ctypes.data, radius.ctypes.data, row.size, dest.ctypes.data)
    return lambda: lib.margin6(*args), dest


def read_input(root, tag, owner_tag, weights, selected, shadow_names):
    hashes = {name: sha(root / name) for name in SOURCE}
    if (root / "complete.json").is_file():
        expected = load_json(root / "complete.json")
        require(all(hashes[k] == expected[k] for k in SOURCE), "input hash")
    meta = load_json(root / "meta.json")
    rows = load_json(root / "models.json")
    tags = [d["tag"] for d in rows]
    require(len(tags) == len(set(tags)), "duplicate model tag")
    idx = tags.index(tag)
    owner = tags.index(owner_tag)
    require(
        rows[owner]["role"] == "owner" and rows[owner]["child"] == "orig",
        "registered source must be original",
    )
    peer_ids = [
        i
        for i, m in enumerate(rows)
        if m["role"] == "peer" and m["arch"] == rows[owner]["arch"]
    ]
    require(idx not in peer_ids, "benchmark target overlaps development peers")
    shadow_ids = []
    for child in shadow_names:
        ids = [
            i
            for i, m in enumerate(rows)
            if m["role"] == "owner"
            and m["arch"] == rows[owner]["arch"]
            and m["i"] == rows[owner]["i"]
            and m["child"] == child
        ]
        require(len(ids) == 1 and child != "orig", f"missing or ambiguous shadow: {child}")
        shadow_ids.append(ids[0])
    require(
        len(set(shadow_ids)) == len(shadow_ids) and idx not in shadow_ids,
        "duplicate shadow or target used as shadow",
    )
    with np.load(root / "replay.npz", allow_pickle=False) as f:
        n = len(f["pool"])
        require(n == meta["pool_n"] and selected.max() < n, "pool size/index")
        selected_meta = {
            k: f[k][selected].tolist() for k in ("pool", "person", "seq", "mount") if k in f
        }
        clips = f["replay"][selected]
    with np.load(root / "labels.npz", allow_pickle=False) as f:
        raw = f["raw"]
        require(raw.shape == (len(tags), n, 2, 20), "raw decision layout")
        raw = np.ascontiguousarray(raw[:, selected])
    hz = meta["hz"]
    c = meta["c"]
    require(1 < c <= 127 and hz in (20, 25, 50), "unsupported rate/class count")
    require(
        clips.shape == (len(selected), 3, hz * 10)
        and clips.dtype == np.float32
        and np.isfinite(clips).all(),
        "clip",
    )
    require(
        np.issubdtype(raw.dtype, np.integer) and raw.min() >= 0 and raw.max() < c, "label range"
    )
    for k in ("mean", "std"):
        v = np.array(meta[k], dtype=np.float32)
        require(
            v.shape == (3,) and np.isfinite(v).all() and (k != "std" or np.all(v > 0)),
            "normalization",
        )
    published = reference(raw.astype(np.int8, copy=False))
    descriptor = rows[idx]
    require(tag and Path(tag).name == tag, "invalid model tag")
    path = weights if weights.is_file() else weights / (tag + ".pt")
    hashes["state_dict"] = sha(path)
    require(hashes["state_dict"] == descriptor["sha"], "weight hash")
    # train.py records the source architecture on a distilled child.
    arch = "sep" if descriptor["child"] == "distill" else descriptor["arch"]
    model = models.net(arch, c)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    require(
        all(torch.isfinite(t).all() for t in model.state_dict().values()), "weight validity"
    )
    params = sum(v.numel() for v in model.parameters())
    require(params == descriptor["params"], "parameter count")
    info = dict(
        inputs=hashes,
        complete_checked=(root / "complete.json").is_file(),
        tag=tag,
        owner=owner_tag,
        arch=arch,
        model_row=idx,
        weights_bytes=path.stat().st_size,
        model_params=params,
        selected=selected.tolist(),
        source_rows=selected_meta,
        peer_tags=[tags[i] for i in peer_ids],
        hz=hz,
        classes=c,
        shadow_tags=[tags[i] for i in shadow_ids],
        normalization={k: meta[k] for k in ("mean", "std")},
    )
    return (
        model.eval(),
        clips,
        raw[idx],
        published[idx],
        published[owner],
        published[peer_ids],
        published[shadow_ids],
        info,
    )


def summary(ns):
    a = np.asarray(ns).ravel()
    return dict(
        n=len(a),
        median_us=float(np.median(a) / 1000),
        p95_us=float(np.percentile(a, 95) / 1000),
        max_us=float(a.max() / 1000),
    )


def measured_blocks(func, reps, group):
    """Amortize timer overhead. Keep FFI/dispatch in each measured block."""
    for _ in range(10):
        func()
    result = []
    for _ in range(reps):
        start = clock()
        for __ in range(group):
            func()
        result.append((clock() - start) / group)
    return np.asarray(result)


def timed_windows(backends, clips, norm, hz, reps, warm):
    """Batch size one. Slice, normalize, predict, and convert the winning label."""
    x = torch.from_numpy(np.ascontiguousarray(clips))
    mu, sd = [torch.tensor(norm[k], dtype=torch.float32).view(1, 3, 1) for k in ("mean", "std")]

    def tick(fn, i, p, t):
        off = (2 * t + p) * (hz // 5)
        z = (x[i : i + 1, :, off : off + 2 * hz] - mu) / sd
        return fn(z).argmax(1).item()

    shape = (reps, len(x), 2, 20)
    decisions = {k: np.empty(shape, dtype=np.int8) for k in backends}
    elapsed = {k: np.empty(shape, dtype=np.int64) for k in backends}
    for fn in backends.values():
        for t in range(warm):
            tick(fn, 0, t % 2, t % 20)
    for r in range(reps):
        # Counterbalance backend order. A phase replays each clip independently.
        for i in range(len(x)):
            for p in PHASES:
                for name in list(backends)[:: 1 if (r + i + p) % 2 == 0 else -1]:
                    fn = backends[name]
                    for t in range(NATIVE):
                        start = clock()
                        label = tick(fn, i, p, t)
                        dt = clock() - start
                        elapsed[name][r, i, p, t] = dt
                        decisions[name][r, i, p, t] = label
    return decisions, elapsed


def sampled_operations(raw, public, owner, peers, table, radius, lib, reps, group):
    """Measure participant-side publication and verifier-side matching separately."""
    times = {}
    scores = {}
    for w in WIDTHS:
        py, native = [], []
        for clip, replay in enumerate(raw):
            for p in PHASES:
                row = np.ascontiguousarray(replay[p], dtype=np.int8)
                target = public[FIRMWARES.index((p, w)), clip]
                labels = row.tolist()
                require(np.array_equal(consume(labels, w), target), "Python voting mismatch")
                py.append(measured_blocks(lambda: consume(labels, w), reps, group))
                if lib is not None:
                    call, out = cpp_vote(lib, row, w)
                    native.append(measured_blocks(call, reps, group))
                    require(np.array_equal(out, target), "C++ voting mismatch")
        times[f"python_vote{w}"] = np.asarray(py)
        if lib is not None:
            times[f"cpp_vote{w}"] = np.asarray(native)
    for method in ("margin_global", "contrast_diff"):
        py, native, result = [], [], []
        for g, row in enumerate(public):
            row = np.ascontiguousarray(row, dtype=np.int8)
            if method == "margin_global":
                fn = lambda: margin_scores(row, owner, radius)
                target = radius - np.count_nonzero(row != owner, axis=(1, 2))
                if lib is not None:
                    call, out = cpp_margin(lib, row, owner, radius)
            else:
                fn = lambda: match(row, table)
                target = direct_scores(row, owner, peers)
                if lib is not None:
                    call, out = cpp_match(lib, row, table)
            require(np.array_equal(fn(), target), f"Python {method} mismatch")
            result.append(target)
            py.append(measured_blocks(lambda: int(fn().max()), reps, group))
            if lib is not None:
                native.append(measured_blocks(call, reps, group))
                require(
                    call() == target.max() and np.array_equal(out, target),
                    f"C++ {method} mismatch",
                )
        times[f"numpy_{method}"] = np.asarray(py)
        if lib is not None:
            times[f"cpp_{method}"] = np.asarray(native)
        scores[method] = np.asarray(result, dtype=np.int64)
    return times, scores


def payload(k, hz, c, owner, table, radius):
    """Logical payload bytes. Link framing, transport and retransmission are excluded."""
    native = k * NATIVE
    sent = k * PUBLIC
    label_bits = (c - 1).bit_length()
    return dict(
        replay_seconds=10 * k,
        frames_per_config=native,
        released_per_config=sent,
        raw_accel_float32_bytes=3 * 4 * hz * 10 * k,
        public_int8_bytes=sent,
        public_packed_bits_per_label=label_bits,
        public_packed_bytes=(label_bits * sent + 7) // 8,
        margin_global_template_bytes=owner.nbytes + radius.nbytes,
        contrast_diff_template_bytes=table.nbytes,
        score_accumulator_bytes=6 * 4,
        vote_history_bytes=5,
        normalization_float32_bytes=6 * 4,
    )


def timed_ticks(raw, elapsed, expected_raw, expected_pub, arrays):
    checks = {}
    for name, labels in raw.items():
        pub = np.stack([publish(v) for v in labels])
        arrays[name + "_raw"] = labels
        arrays[name + "_published"] = pub
        arrays[name + "_window_ns"] = elapsed[name]
        checks[name] = dict(
            first_pass_raw_vs_reference=int((labels[0] != expected_raw).sum()),
            first_pass_public_vs_reference=int((pub[0] != expected_pub).sum()),
            all_pass_raw_vs_reference=int((labels != expected_raw).sum()),
            all_pass_public_vs_reference=int((pub != expected_pub).sum()),
            unstable_raw=int((labels != labels[0]).sum()),
        )
    checks["between_cpu_backends"] = {
        "raw": int((raw["eager"] != raw["script"]).sum()),
        "public": int((arrays["eager_published"] != arrays["script_published"]).sum()),
    }
    return checks


def save_report(dest, arrays, report):
    path = dest / "observations.npz"
    np.savez_compressed(path, **arrays)
    report["observations_sha256"] = sha(path)
    with (dest / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report


def run(args):
    configure()
    selected = parse_indices(args.indices)
    require(min(args.rounds, args.warm, args.groups, args.group_size) > 0, "benchmark counts")
    require(
        not args.output.exists() or not any(args.output.iterdir()),
        "use an empty output directory",
    )
    loaded = read_input(
        args.root,
        args.tag,
        args.owner or args.tag,
        args.weights,
        selected,
        args.shadows.split(","),
    )
    model, clips, raw, public, owner, peers, shadows, info = loaded
    owner = np.ascontiguousarray(owner)
    table = contrast_table(owner, peers, info["classes"])
    radius = margin_radius(owner, shadows)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "network.ts"
    # File streams also work with Unicode paths on Windows.
    with path.open("xb") as out:
        torch.jit.save(torch.jit.script(model), out)
    with path.open("rb") as src:
        script = torch.jit.load(src, map_location="cpu").eval()
    arrays = dict(
        indices=selected,
        reference_raw=raw,
        reference_published=public,
        owner_template=owner,
        radii=radius,
        contrast_lookup=table,
    )
    with torch.inference_mode():
        labels, elapsed = timed_windows(
            {"eager": model, "script": script},
            clips,
            info["normalization"],
            info["hz"],
            args.rounds,
            args.warm,
        )
    agreement = timed_ticks(labels, elapsed, raw, public, arrays)
    exact = all(v == 0 for section in agreement.values() for v in section.values())
    ctx = compiled() if args.cpp else nullcontext((None, None))
    with ctx as (lib, build):
        times, scores = sampled_operations(
            raw, public, owner, peers, table, radius, lib, args.groups, args.group_size
        )
    arrays.update({name + "_block_ns": data for name, data in times.items()})
    arrays.update({name + "_score_matrix": data for name, data in scores.items()})
    operations = {}
    for name, data in times.items():
        operations[name] = summary(data)
        if "vote" in name:
            operations[name]["median_us_per_tick"] = float(np.median(data) / (1000 * NATIVE))
            operations[name]["p95_us_per_tick"] = float(
                np.percentile(data, 95) / (1000 * NATIVE)
            )
    windows = {}
    for name, data in elapsed.items():
        stats = summary(data)
        stats["fraction_over_400ms"] = float((data > 400_000_000).mean())
        stats["p95_fraction_of_400ms"] = stats["p95_us"] / 400_000
        stats["phase_median_us"] = [float(np.median(data[:, :, p, :]) / 1000) for p in PHASES]
        stats["median_clip_compute_ms"] = float(np.median(data.sum(-1)) / 1e6)
        windows[name] = stats
    report = dict(
        status="EXACT" if exact else "DECISION_MISMATCH",
        utc=datetime.now(timezone.utc).isoformat(),
        dataset=args.root.name,
        **info,
        script_bytes=path.stat().st_size,
        script_sha256=sha(path),
        build=build,
        code_sha256={f.name: sha(f) for f in (Path(__file__), Path(models.__file__))},
        runtime=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            torch=torch.__version__,
            platform=platform.system(),
            processor=cpu_name(),
            threads=torch.get_num_threads(),
            interop=torch.get_num_interop_threads(),
            mkldnn=torch.backends.mkldnn.enabled,
            batch_size=1,
        ),
        rounds=args.rounds,
        warmup_predictions_per_backend=args.warm,
        groups=args.groups,
        calls_per_group=args.group_size,
        firmware_phase_ms_width=[[200 * p, w] for p, w in FIRMWARES],
        raw_first_pass_count=int(raw.size),
        published_first_pass_count=int(public.size),
        comparisons=agreement,
        window=windows,
        operations=operations,
        scores={
            key: dict(
                per_firmware=matrix.max(1).tolist(),
                maximizing_template=matrix.argmax(1).tolist(),
            )
            for key, matrix in scores.items()
        },
        cost=payload(len(selected), info["hz"], info["classes"], owner, table, radius),
        scope=(
            "Single-thread CPU software replay, wall time without sensor arrival waits. "
            "Operations report grouped mean duration per full 20-tick vote block or one "
            "complete six-template scoring pass on recorded labels, including final max. "
            "Logical payload excludes link and file overhead."
        ),
    )
    return save_report(args.output, arrays, report)


def parser():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, help="directory containing one dataset's prediction arrays"
    )
    p.add_argument(
        "--weights", type=Path, required=True, help="state_dict path or weights directory"
    )
    p.add_argument("--tag", required=True, help="model tag in models.json")
    p.add_argument(
        "--owner", help="registered owner tag, default to --tag if itself the original"
    )
    p.add_argument(
        "--indices", required=True, help="comma list or JSON vector path of replay row IDs"
    )
    p.add_argument(
        "--shadows", default="p20,p35,q5,short", help="shadow children from protocol"
    )
    p.add_argument("--output", type=Path, required=True, help="new, non-existing directory")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--warm", type=int, default=50)
    p.add_argument("--groups", type=int, default=20)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--cpp", action="store_true", help="include C++ microbenchmarks")
    return p


if __name__ == "__main__":
    report = run(parser().parse_args())
    print(
        json.dumps(
            {k: report[k] for k in ("status", "window", "comparisons", "cost")}, indent=2
        )
    )
    sys.exit(0 if report["status"] == "EXACT" else 2)
