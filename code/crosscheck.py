"""Independently verify the nominal 40 s panel and its optimization certificates.

Reconstruct selections, templates, decisions and metrics from predictions.
The supplied clips and dual vectors serve as witnesses for the optimizer.
"""

import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import argparse
import hashlib
import json
import re
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


from integrity import STUDY, check_inputs

PIN = {"configuration": STUDY["config_sha256"], "prepared": STUDY["arrays_sha256"]}
DATA = (256, 319, 341, 507)
ARCH = ("cnn", "res")
SHADOW = ("p20", "p35", "q5", "short")
PRIMARY = ("q4", "p30", "ft")
CHILD = ("orig",) + PRIMARY + ("n10", "p50", "q8", "distill")
MAIN = "optimal_diff"
BASE = ("akh", "fbi", "sac", "it")
FIXED = (MAIN, "optimal_global", "signedmean_diff", "margin_diff", "contrast_diff")
METHODS = FIXED + BASE
SEEDS = (731, 732, 733)
PLANS = tuple((m, s) for m in METHODS for s in (SEEDS if m in BASE else SEEDS[:1]))
KEY = ["dataset", "arch", "owner", "method", "seed", "child", "firm"]
FIELDS = ["margin", "unique", "threshold", "score", "auc", "tpr", "fpr", "fa_any", "worst_auc"]
DEN = 2**32


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def frozen(root):
    check_inputs(root / "input")


def prepared(root, d):
    """Check data from the prepared arrays and source run records only."""
    folder = root / "input" / "inputs"
    doc = read_json(folder / f"{d}.json")
    src = read_json(folder / f"{d}-source.json")
    file = folder / f"{d}.npz"
    check(
        d == doc["uci"] == src["uci"]
        and doc["sha256"] == src["sha256"]
        and doc["npz_sha256"] == digest(file),
        f"Provenance {d}",
    )
    with np.load(file, allow_pickle=False) as z:
        x, y, person, seq, hz = (z[v] for v in ("x", "y", "sub", "seq", "hz"))
    hz = int(hz)
    people = np.unique(person)
    c = doc["classes"]
    records, files = doc["sequence_records"], doc["sources"]
    check(
        hz == doc["hz"]
        and x.shape == (doc["kept"], 3)
        and np.isfinite(x).all()
        and person.shape == seq.shape == y.shape == (len(x),),
        f"Array shapes {d}",
    )
    check(
        people.tolist() == doc["subject_ids"]
        and len(people) == doc["subjects"]
        and np.bincount(y).tolist() == doc["samples_by_y"]
        and np.array_equal(np.unique(y), np.arange(c)),
        f"Labels {d}",
    )
    check(
        sum(t["rows"] for t in files) == doc["raw_rows"]
        and len(records) == doc["sequences"]
        and Counter(r[5] for r in records) == doc["sequence_starts"],
        f"Source counts {d}",
    )
    if d == 341:
        check(
            doc["excluded_transition_samples"] + doc["excluded_unannotated_samples"]
            == doc["excluded"],
            "HAPT exclusion totals",
        )
    if d == 507:
        check(
            doc["resampling_delta"] == len(x) - doc["raw_rows"]
            and doc["excluded"] == 0
            and doc["resampled_step_ns"] == 50_000_000,
            "WISDM grid",
        )
    else:
        check(doc["raw_rows"] == doc["excluded"] + len(x), f"Retention {d}")
    tail, points, raw_counts = Counter(), Counter(), Counter()
    pos = 0
    for index, rec in enumerate(records):
        source, start, at, n, activity, reason, *extra = rec
        f = files[source]
        check(pos == at and n > 0 and start >= tail[source], f"Run order {d}/{index}")
        sl = slice(pos, pos + n)
        check(
            (seq[sl] == index).all()
            and (person[sl] == f["subject"]).all()
            and (y[sl] == activity).all(),
            f"Run ID {d}/{index}",
        )
        raw = n
        if d == 507:
            first, last, raw, final = extra
            check(
                n == 1 + (last - first) // 50_000_000
                and final == first + (n - 1) * 50_000_000
                and raw > 0
                and start == tail[source],
                f"Grid endpoint {index}",
            )
        tail[source] = start + raw
        check(tail[source] <= f["rows"], f"Run overrun {d}/{index}")
        points[source] += n
        raw_counts[source] += raw
        pos += n
    check(
        pos == len(x)
        and all(points[i] == f["kept"] for i, f in enumerate(files))
        and sum(raw_counts.values()) + doc["excluded"] == doc["raw_rows"],
        f"Run totals {d}",
    )

    # Reconstruct windows from the recorded run lengths, without scanning for
    # the same sequence breaks as the training implementation.
    perm = np.random.default_rng(5819 + d).permutation(people)
    t = round(len(people) / 5)
    groups = dict(
        train=perm[2 * t :].tolist(), audit=perm[t : 2 * t].tolist(), test=perm[:t].tolist()
    )
    which = {p: split for split, group in groups.items() for p in group}
    check(len(which) == len(people), f"Split overlap {d}")
    pieces = {key: [] for key in groups}
    for source, _, at, n, *_ in records:
        group = which[files[source]["subject"]]
        span, stride = (10 * hz, 10 * hz) if group == "audit" else (2 * hz, 2 * hz // 5)
        count = max(0, 1 + (n - span) // stride)
        pieces[group].append(at + np.arange(count, dtype=np.int64) * stride)
    train, library, test = (np.concatenate(pieces[key]) for key in groups)
    check(
        len(np.unique(y[train])) == c
        and len(library) >= 96
        and np.all(np.diff(library) >= 10 * hz),
        f"Window coverage {d}",
    )
    base = np.random.default_rng(5819 + 100 * d).permutation(library)[:96]
    norm = x[np.isin(person, groups["train"])]
    mean, sd = (
        fn(norm, axis=0, dtype=np.float64).astype(np.float32) for fn in (np.mean, np.std)
    )
    check(np.all(sd > 0), f"Degenerate scale {d}")
    orientations = [[0, 0]] + [[a, deg] for a in range(3) for deg in (30, -30, 60, -60)]
    meta = dict(
        **groups,
        hz=hz,
        c=c,
        train_n=len(train),
        test_n=len(test),
        pool_total=len(library),
        pool_n=1248,
        base_n=96,
        mean=mean.tolist(),
        std=sd.tolist(),
        mounts=orientations,
    )
    pool = np.tile(base, 13)
    arrays = dict(
        train_i=train,
        test_i=test,
        test_sub=person[test],
        test_y=y[test],
        pool=pool,
        label=y[pool],
        person=person[pool],
        seq=seq[pool],
        mount=np.repeat(orientations, 96, 0),
    )
    raw = np.stack([x[i : i + 10 * hz].T for i in base])
    summary = dict(
        dataset=d,
        hz=hz,
        classes=c,
        raw=doc["raw_rows"],
        kept=len(y),
        runs=len(records),
        people=groups,
        train=len(train),
        test=len(test),
        pool=len(library),
        test_classes=len(np.unique(y[test])),
        pool_classes=len(np.unique(y[library])),
        base_classes=len(np.unique(y[base])),
        base_people=len(np.unique(person[base])),
    )
    return summary, meta, arrays, raw


def expected_ledger(d, c):
    """Independent model roster, parameter counts and seed addresses."""
    final = 97 * c
    conv = 3 * 32 * 7 + 32 * 64 * 5 + 64 * 96 * 5 + 2 * (32 + 64 + 96)
    residual = conv - 2 * 64 * 96 + 8 * (32**2 + 64**2) + 4 * (32 + 64)
    sep = 3 * 32 * 9 + 2 * 32 + sum(a * (7 + b) + 2 * (a + b) for a, b in ((32, 64), (64, 96)))
    params = dict(cnn=conv + final, res=residual + final, sep=sep + final)
    epochs = 28 if d == 507 else 18
    extra = SHADOW + CHILD[1:]
    entries = []
    for a, arch in enumerate((*ARCH, "sep")):
        for r, (role, count) in enumerate(zip(("owner", "peer", "cal", "neg"), (8, 8, 19, 24))):
            if arch == "sep":
                count = 16 if role == "neg" else 0
            for i in range(count):
                initial = 36104 + d * 10000 + a * 2000 + r * 100 + i
                for v in ("orig",) + extra if role == "owner" else ("orig",):
                    seed = initial if v == "orig" else initial + 1000 + 50 * extra.index(v)
                    epochs_used = {"orig": epochs, "distill": epochs, "short": 1, "ft": 4}.get(
                        v, 0
                    )
                    entries.append(
                        dict(
                            tag=f"{arch}_{role}{i}_{v}",
                            arch=arch,
                            role=role,
                            i=i,
                            child=v,
                            seed=seed,
                            epochs=epochs_used,
                            params=params["sep" if v == "distill" else arch],
                        )
                    )
    check(len(entries) == len(set(v["seed"] for v in entries)) == 310, "Roster cardinality")
    return entries


def check_predictions(root, d, meta, arrays, raw):
    sub = root / "out" / str(d)
    manifest = read_json(sub / "complete.json")
    check(
        set(manifest) == {"models.json", "meta.json", "replay.npz", "labels.npz"},
        f"Prediction file list {d}",
    )
    for name, h in manifest.items():
        check(h == digest(sub / name), f"Prediction file hash {d}/{name}")
    returned = read_json(sub / "meta.json")
    for key, value in meta.items():
        if key in ("mean", "std"):
            np.testing.assert_allclose(returned[key], value, rtol=1e-6, atol=1e-7)
        else:
            check(returned[key] == value, f"Metadata {d}/{key}")
    with np.load(sub / "replay.npz", allow_pickle=False) as replay:
        for name, expected in arrays.items():
            np.testing.assert_array_equal(replay[name], expected, err_msg=f"Replay {d}/{name}")
        views = replay["replay"].reshape(13, *raw.shape)
        np.testing.assert_array_equal(views[0], raw)
        for j, (axis, deg) in enumerate(meta["mounts"]):
            vector = np.eye(3)[axis]
            cross = np.cross(vector, np.eye(3)).T
            a = np.deg2rad(deg)
            matrix = np.eye(3) + np.sin(a) * cross + (1 - np.cos(a)) * cross @ cross
            predicted = np.einsum("ij,bjt->bit", matrix, raw)
            tol = 5e-7 * max(1, np.max(np.abs(raw)))
            np.testing.assert_allclose(views[j], predicted, rtol=0, atol=tol)
    models = read_json(sub / "models.json")
    ledger = expected_ledger(d, meta["c"])
    check(len(models) == len(ledger), f"Roster size {d}")
    for item, expected in zip(models, ledger):
        check(
            all(item[name] == val for name, val in expected.items() if name != "epochs")
            and len(item["loss"]) == expected["epochs"]
            and np.all(np.isfinite(item["loss"]))
            and re.fullmatch("[0-9a-f]{64}", item["sha"]),
            f"Roster {d}/{expected['tag']}",
        )
    shapes = dict(
        raw=(310, 1248, 2, 20),
        rotated=(310, 1248, 2, 20),
        repeat=(310, 1248, 20, 5, 2),
        test=(310, meta["test_n"]),
    )
    with np.load(sub / "labels.npz", allow_pickle=False) as labels:
        for name, shape in shapes.items():
            v = labels[name]
            check(
                v.shape == shape
                and v.dtype == np.int8
                and v.min() >= 0
                and v.max() < meta["c"],
                f"Label axes {d}/{name}",
            )
            if name == "raw":
                native = v
    return native, ledger


def released(native):
    """Count support by lag. A tied newer symbol displaces an older winner."""
    check(native.ndim == 4 and native.shape[2:] == (2, 20), "Expected model, clip, phase, tick")
    m, n = native.shape[:2]
    result = np.empty((m, 6, n, 16), native.dtype)
    for p in range(2):
        x = native[:, :, p]
        lag = [x[:, :, 4 - j : 20 - j] for j in range(5)]
        result[:, p] = lag[0]
        result[:, p + 2] = np.where(lag[1] == lag[2], lag[1], lag[0])
        best = np.zeros_like(lag[0], dtype=np.uint8)
        for i in reversed(range(5)):
            count = np.ones_like(best)
            for j in range(5):
                if j != i:
                    count += lag[i] == lag[j]
            improve = count >= best
            result[:, p + 4][improve] = lag[i][improve]
            best[improve] = count[improve]
    return result


def design(owner, shadows, peers):
    # Distance tensors retain their native axes. No flattened signed matrix.
    g, n = owner.shape[:2]
    across = np.empty((g, len(peers), g, n), np.int16)
    drift = np.empty((g, len(shadows), n), np.int16)
    for j in range(g):
        across[j] = np.count_nonzero(peers != owner[j], axis=-1)
        drift[j] = np.count_nonzero(shadows[:, j] != owner[j], axis=-1)
    return across, drift


def profile(across, drift, idx):
    radius = np.max(drift[..., idx].sum(-1), axis=1)
    separation = np.min(across[..., idx].sum(-1), axis=(1, 2))
    return radius, separation, int(np.min(separation - radius))


def certify(across, drift, weights, idx, stored):
    g, p, h, n = across.shape
    b = drift.shape[1]
    w = np.asarray(weights)
    scaled = DEN * w
    check(
        w.shape == (g * p * h * b,)
        and (w >= 0).all()
        and (w <= 1).all()
        and np.array_equal(scaled, np.rint(scaled)),
        "Invalid dual precision or range",
    )
    q = scaled.astype(np.int64).reshape(g, p, h, b)
    check(q.sum() == DEN, "Invalid dual mass")
    check(len(set(idx)) == len(idx) and min(idx) >= 0 and max(idx) < n, "Invalid replay set")
    # Integer marginals on the two separate tensors keep the witness exact.
    col = np.einsum("gph,gphn->n", q.sum(3), across, dtype=np.int64)
    col -= np.einsum("gb,gbn->n", q.sum((1, 2)), drift, dtype=np.int64)
    numerator = int(np.sort(col)[-len(idx) :].sum())
    upper = numerator / DEN
    radius, separation, lower = profile(across, drift, idx)
    check(stored == upper and lower * DEN <= numerator, "Inconsistent dual bound")
    return dict(
        radius=radius.tolist(),
        separation=separation.tolist(),
        lower=lower,
        upper=upper,
        gap=numerator // DEN - lower,
        midpoint_edits=(lower - 1) // 2 if lower > 0 else None,
    )


def decode(obs, owner, peers, radius):
    """Independent Hamming identities. All inputs already restricted to S."""
    m, h, k, t = obs.shape
    z = obs.reshape(m * h, k * t)
    distance = np.array([np.count_nonzero(z != row.ravel(), axis=1) for row in owner])
    contrasts = -len(peers) * distance
    for bank_row in peers:
        for g, row in enumerate(bank_row):
            contrasts[g] += np.count_nonzero(z != row.ravel(), axis=1)
    global_score = np.max(radius[:, None] - distance, axis=0)
    return contrasts.max(0).reshape(m, h), global_score.reshape(m, h)


def nmi(x, z):
    """Contingency-table normalized mutual information on correctness bits."""

    def term(p):
        return -p * np.log(np.where(p > 0, p, 1.0))

    f11, f10, f01, f00 = (
        np.mean((x == a) & (z == b), axis=-1) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))
    )
    hx = term(f11 + f10) + term(f01 + f00)
    hz = term(f11 + f01) + term(f10 + f00)
    hxy = term(f11) + term(f10) + term(f01) + term(f00)
    scale = np.minimum(hx, hz)
    value = np.divide(hx + hz - hxy, scale, where=scale > 0, out=np.zeros_like(scale))
    return value.clip(0, 1)


def comparator(name, obs, owner, truth):
    m, h, k, t = obs.shape
    z, x = obs.reshape(m * h, k * t), owner.reshape(h, k * t)
    target = np.repeat(truth, t)
    best = np.zeros(m * h)
    if name == "sac":
        left, right = np.triu_indices(k * t, 1)
        tri = z[:, left] == z[:, right]
    for row in x:
        if name == "fbi":
            scores = nmi(row == target, z == target)
        elif name == "sac":
            mismatches = np.count_nonzero(tri != (row[left] == row[right]), axis=1)
            scores = 1 - 2 * mismatches / ((k * t) ** 2)
        elif name == "akh":
            mask = x[0] != target
            if not np.any(mask):
                break
            scores = np.mean(z[:, mask] == row[mask], axis=1)
        elif name == "it":
            scores = np.mean(z == row, axis=1)
        else:
            raise ValueError(name)
        np.maximum(best, scores, out=best)
    return best.reshape(m, h)


def rank(positive, negatives):
    ordered = np.sort(negatives)
    lo = np.searchsorted(ordered, positive, side="left")
    hi = np.searchsorted(ordered, positive, side="right")
    return (lo + hi) / (2 * len(negatives))


def metrics(scores, cal, neg, pos):
    threshold = float(scores[cal].max())
    n, p = scores[neg], scores[pos]
    worst = rank(p.min(axis=1), n.max(axis=1))
    union = float(np.mean(n.max(axis=1) > threshold))
    rows = []
    for h in range(n.shape[1]):
        auc = rank(p[:, h], n[:, h])
        fpr = float(np.mean(n[:, h] > threshold))
        for i in range(len(pos)):
            rows.append(
                dict(
                    firm=h,
                    threshold=threshold,
                    score=p[i, h],
                    auc=auc[i],
                    tpr=int(p[i, h] > threshold),
                    fpr=fpr,
                    fa_any=union,
                    worst_auc=worst[i],
                )
            )
    return rows


def reference_clips(name, seed, owner, peers, truth):
    """Audit four discrete comparison selectors on the native (g=0) stream."""
    rng = np.random.default_rng(seed)
    n, ticks = owner.shape
    order = rng.permutation(n)
    error = owner != truth[:, None]
    if name == "sac":
        return order[:4]
    if name == "akh":
        sampled = rng.permutation(np.nonzero(error)[0])
        return np.array(list(dict.fromkeys([*sampled, *order]))[:4])
    kept = []
    if name == "it":
        # A pair with distinct previous answers can never rejoin the same group.
        bank = np.vstack((owner[None], peers))
        same = np.all(bank[:, None] == bank[None, :], axis=-1)
        active = np.ones(same.shape[:2], bool)
    for step in range(4):
        if name == "fbi":
            cost = np.abs(error[kept].sum() + error.sum(1) - (step + 1) * ticks / 2)
        elif name == "it":
            group_size = (same & active[:, :, None]).sum(1)
            cost = np.log2(group_size).mean(0).round(12)
        else:
            raise ValueError(name)
        cost[kept] = np.inf
        chosen = order[np.argmin(cost[order])]
        kept.append(chosen)
        if name == "it":
            active &= same[:, :, chosen]
    return np.asarray(kept)


def analyze_source(pub, ledger, src, selections, scores, arrays, dataset):
    owner = ledger[src]
    tag, arch, i = (owner[k] for k in ("tag", "arch", "i"))
    by_tag = {m["tag"]: j for j, m in enumerate(ledger)}

    def role(r, count):
        return [by_tag[f"{arch}_{r}{j}_orig"] for j in range(count)]

    def variants(names):
        return [by_tag[f"{arch}_owner{i}_{v}"] for v in names]

    peer, cal, neg = role("peer", 8), role("cal", 19), role("neg", 24)
    sh, pos = variants(SHADOW), variants(CHILD)
    check(len(set(peer + cal + neg + sh + pos)) == 63, f"Disjoint model roles {tag}")
    templates, peers = pub[src], pub[peer]
    across, drift = design(templates, pub[sh], peers)

    def clips(method, seed):
        item = selections.loc[(tag, method, seed)]
        check(
            item["arch"] == arch and item["key"] == f"{src}_4_{method}_{seed}",
            f"Selection key {tag}",
        )
        ids = [int(v) for v in item["clips"].split()]
        check(
            len(set(ids)) == len(ids) == 4 and min(ids) >= 0 and max(ids) < pub.shape[2],
            f"Clip set {tag}/{method}",
        )
        unique = len(set(arrays["pool"][ids]))
        radius, _, margin = profile(across, drift, ids)
        check(
            item["unique"] == unique and item["margin"] == margin, f"Clip margin {tag}/{method}"
        )
        return item, ids, unique, radius, margin

    item, chosen, _, _, _ = clips(MAIN, 731)
    certificate = certify(across, drift, scores[f"{src}_dual_4"], chosen, item["upper"])
    check(certificate["lower"] >= clips("margin_diff", 731)[-1], f"Weaker than greedy {tag}")
    means = across.sum((0, 1, 2)) * drift.shape[1] - drift.sum((0, 1)) * len(peer) * len(
        templates
    )
    rows, differences = [], 0
    for method, seed in PLANS:
        item, idx, unique, radius, margin = clips(method, seed)
        if method == "optimal_global":
            check(
                idx == chosen and item["upper"] == certificate["upper"],
                f"Mismatched design {tag}",
            )
        if method == "signedmean_diff":
            check(
                np.array_equal(idx, np.argsort(-means, kind="stable")[:4]), f"Signed mean {tag}"
            )
        obs, ref = pub[:, :, idx], templates[:, idx]
        if method in BASE:
            native = reference_clips(method, seed, templates[0], peers[:, 0], arrays["label"])
            check(np.array_equal(idx, native), f"Selector {dataset}/{tag}/{method}/{seed}")
            val = comparator(method, obs, ref, arrays["label"][idx])
        else:
            diff, global_score = decode(obs, ref, peers[:, :, idx], radius)
            val = global_score if method == "optimal_global" else diff
            check(
                global_score[sh].min() >= 0 and global_score[peer].max() == -margin,
                f"Design score identity {dataset}/{tag}/{method}",
            )
        saved = scores[item["key"] + "_nominal"]
        check(
            saved.shape == val.shape and np.isfinite(saved).all(), f"Saved scores {item['key']}"
        )
        if method == "fbi":
            # Entropy evaluations can differ at the last bit across libm versions.
            # Preserve the recorded binary64 tie convention *only* after agreement.
            np.testing.assert_allclose(saved, val, atol=1e-12, rtol=0, err_msg=f"FBI {tag}")
            differences += int(np.count_nonzero(saved != val))
            val = saved
        else:
            np.testing.assert_array_equal(saved, val, err_msg=f"Scores {dataset}/{item['key']}")
        scored = metrics(val, cal, neg, pos)
        for at, m in enumerate(scored):
            rows.append(
                dict(
                    dataset=dataset,
                    arch=arch,
                    owner=tag,
                    method=method,
                    seed=seed,
                    child=CHILD[at % len(pos)],
                    margin=margin,
                    unique=unique,
                    **m,
                )
            )
    result = dict(dataset=dataset, arch=arch, owner=tag, clips=chosen, **certificate)
    return rows, result, differences


def compare_screen(root, computed):
    path = root / "screen.csv"
    blocks, count = [], 0
    for frame in pd.read_csv(path, chunksize=100000, float_precision="round_trip"):
        count += len(frame)
        use = (frame.scenario == "nominal") & (frame.k == 4) & frame.method.isin(METHODS)
        blocks.append(frame.loc[use, KEY + FIELDS])
    # 95 plans per budget, 93 nonperiodic plans also under 6+6+2 stress profiles.
    check(count == 64 * 8 * (95 * 5 * 6 + 93 * 14), f"Unexpected panel row count {count}")
    actual = (
        pd.concat(blocks, ignore_index=True).set_index(KEY, verify_integrity=True).sort_index()
    )
    expected = computed.set_index(KEY, verify_integrity=True).sort_index()
    check(actual.index.equals(expected.index), "Missing or extra screen rows")
    for name in FIELDS:
        a, b = actual[name].to_numpy(), expected[name].to_numpy()
        bad = np.flatnonzero(a != b)
        if len(bad):
            j = bad[0]
            raise ValueError(f"{name} {actual.index[j]} stored {a[j]} expected {b[j]}")
    return dict(rows=count, checked=len(actual), screen_sha256=digest(path))


def claims(data):
    """Stratified paired percentile inference on the primary endpoint only."""
    primary = data.loc[data.child.isin(PRIMARY)]
    grouped = primary.groupby(["dataset", "arch", "owner", "method"]).auc.mean()
    table = grouped.unstack("method")[list(METHODS)]
    expected = [(d, a, f"{a}_owner{i}_orig") for d, a, i in product(DATA, ARCH, range(8))]
    check(
        table.index.to_list() == expected and np.isfinite(table.to_numpy()).all(),
        "Incomplete owner panel",
    )
    means = table.to_numpy().reshape(8, 8, len(METHODS))
    # The resampling unit is an owner fit within a corpus and architecture.
    # Each owner has 3 children x 6 profiles, with either 1 or 3 seeds.
    # Ranks have denominator 48. Use common integer units through resampling
    # so a zero lower limit cannot turn positive by summation roundoff.
    scale = 48 * 3 * 6 * 3
    units = np.rint(means * scale).astype(np.int64)
    check(np.allclose(units / scale, means, atol=1e-14, rtol=0), "Invalid AUROC rank grid")
    point = units.sum(axis=(0, 1)) / (64 * scale)
    rng = np.random.default_rng(20261229)
    draws = np.zeros((20000, len(METHODS) - 1), dtype=np.int64)
    for cell in units:
        counts = rng.multinomial(8, np.ones(8) / 8, size=len(draws))
        draws += counts @ (cell[:, :1] - cell[:, 1:])
    left, right = np.quantile(draws, [0.025, 0.975], axis=0) / (64 * scale)
    contrasts = {
        m: dict(
            auc=float(point[j + 1]),
            delta=float(point[0] - point[j + 1]),
            lo95=float(left[j]),
            hi95=float(right[j]),
        )
        for j, m in enumerate(METHODS[1:])
    }
    passed = bool(point[0] >= 0.85)
    wins = all(contrasts[m]["lo95"] > 0 for m in BASE)
    return dict(
        main=MAIN,
        k=4,
        children=PRIMARY,
        owner_fits=64,
        auc=float(point[0]),
        comparisons=contrasts,
        auc_at_least_085=passed,
        all_four_positive_lower_bounds=wins,
        joint_primary_criterion=passed and wins,
        bootstrap_seed=20261229,
        draws=len(draws),
        uncertainty="paired owner fits, fixed data, banks and eight strata, marginal intervals",
    )


def run(root, inputs_only=False):
    frozen(root)
    report = dict(
        mode="prepared inputs" if inputs_only else "nominal 40 s",
        pins=PIN,
        numpy=np.__version__,
        pandas=pd.__version__,
        prepared=[],
    )
    rows, certificates, fbi_diff = [], [], 0
    for d in DATA:
        summary, meta, arrays, raw = prepared(root, d)
        report["prepared"].append(summary)
        if inputs_only:
            continue
        native, ledger = check_predictions(root, d, meta, arrays, raw)
        pub = released(native)
        folder = root / "analysis"
        sel = pd.read_csv(folder / f"{d}-selections.csv", float_precision="round_trip")
        check(
            len(sel) == 16 * 95 * 5 and (sel.dataset == d).all() and sel.key.is_unique,
            f"Selection panel size {d}",
        )
        keep = sel.loc[(sel.k == 4) & sel.method.isin(METHODS)]
        check(len(keep) == 16 * len(PLANS), f"Selection roster {d}")
        lookup = keep.set_index(["owner", "method", "seed"], verify_integrity=True).sort_index()
        for j, model in enumerate(ledger):
            if model["role"] != "owner" or model["child"] != "orig":
                continue
            with np.load(folder / f"{d}-{j}-scores.npz", allow_pickle=False) as scores:
                group, certificate, diffs = analyze_source(
                    pub, ledger, j, lookup, scores, arrays, d
                )
            rows.extend(group)
            certificates.append(certificate)
            fbi_diff += diffs
    if inputs_only:
        return report, None
    computed = pd.DataFrame(rows)
    check(
        len(certificates) == 64 and len(rows) == 64 * len(PLANS) * 6 * 8,
        "Check panel cardinality",
    )
    report.update(compare_screen(root, computed))
    report.update(
        certificate_count=64,
        fbi_sub_tolerance_differences=fbi_diff,
        claims=claims(computed),
        certificates=certificates,
    )
    return report, computed


def selftest():
    """Controls generated entirely in memory."""
    rng = np.random.default_rng(5477)
    z = rng.integers(0, 4, (7, 9, 2, 20), dtype=np.int8)
    z[0, 0, 0, :5] = [2, 1, 2, 1, 0]
    f = released(z)
    for m, n, p, tick in product(range(7), range(9), range(2), range(4, 20)):
        for j, width in enumerate((1, 3, 5)):
            values = z[m, n, p, tick - width + 1 : tick + 1].tolist()
            expected = max(reversed(values), key=values.count)
            check(f[m, 2 * j + p, n, tick - 4] == expected, "Filter control")
    check(f[0, 4, 0, 0] == 1 and f[0, 2, 0, 0] == 0, "Recency of tied modes")
    ids = [0, 3, 6, 8]
    owner, shadow, peer = f[0], f[1:3], f[3:6]
    d, r = design(owner, shadow, peer)
    full = []
    for g, m, h, b in product(range(6), range(3), range(6), range(2)):
        full.append((owner[g] != peer[m, h]).sum(1) - (owner[g] != shadow[b, g]).sum(1))
    full = np.array(full)
    mass = np.zeros(len(full))
    mass[[0, 33, 112]] = [0.5, 0.25, 0.25]
    upper = float(np.sort(mass @ full)[-4:].sum())
    cert = certify(d, r, mass, ids, upper)
    check(cert["lower"] == full[:, ids].sum(1).min(), "Lower bound")
    for bad_w, bad_idx, bad_u in (
        (mass * 2, ids, upper),
        (mass, ids, upper + 0.5),
        (mass, [0, 0, 6, 8], upper),
        (mass + 1e-12, ids, upper),
    ):
        try:
            certify(d, r, bad_w, bad_idx, bad_u)
        except ValueError:
            continue
        raise AssertionError("Corrupt certificate accepted")
    ref, bank, obs = owner[:, ids], peer[:, :, ids], f[:, :, ids]
    radius = np.array(cert["radius"])
    contrast, glob = decode(obs, ref, bank, radius)
    for m, h in product(range(7), range(6)):
        stream = obs[m, h]
        expected = max(
            3 * np.sum(stream == ref[g]) - np.sum(stream == bank[:, g]) for g in range(6)
        )
        check(contrast[m, h] == expected, "Matched contrast")
    check(glob[1:3].min() >= 0 and glob[3:6].max() == -cert["lower"], "Radius decoder")
    # Perfect design, then a collision and a negative signed upper bound.
    ref = np.zeros((6, 4, 16), int)
    bank = np.ones((8, 6, 4, 16), int)
    sh = np.zeros((4, 6, 4, 16), int)
    w = np.zeros(1152)
    w[0] = 1.0
    for shadows, peers, score in ((sh, bank, 64), (sh, 0 * bank, 0), (1 + sh, 0 * bank, -64)):
        value = certify(*design(ref, shadows, peers), w, [0, 1, 2, 3], score)
        check(value["lower"] == score and value["gap"] == 0, "Signed design control")
    truth = np.zeros(4, int)
    binary = ref.copy()
    binary[:, :, ::2] = 1
    samples = np.stack((binary, 1 - binary, ref))
    for name, expected in (
        ("fbi", [1, 1, 0]),
        ("sac", [1, 1, 0.5]),
        ("it", [1, 0, 0.5]),
        ("akh", [1, 0, 0]),
    ):
        np.testing.assert_array_equal(comparator(name, samples, binary, truth)[:, 0], expected)
        check(
            np.array_equal(
                reference_clips(name, 731, ref[0], bank[:, 0], truth),
                np.random.default_rng(731).permutation(4),
            ),
            f"Tie {name}",
        )
    check(not comparator("akh", samples, ref, truth).any(), "Empty AKH mask")
    # Tied threshold rejects. The second negative crosses in one profile only.
    values = np.array([[1, 3], [2, 1], [3, 4], [3, 5]])
    results = metrics(values, [0], [1, 2], [3])
    check(
        [m["auc"] for m in results] == [0.75, 1.0]
        and [m["tpr"] for m in results] == [0, 1]
        and [m["fpr"] for m in results] == [0, 0.5]
        and results[0]["fa_any"] == 0.5
        and results[0]["worst_auc"] == 0.5,
        "Strict threshold and half ties",
    )
    synthetic = pd.DataFrame(
        [
            dict(
                dataset=d,
                arch=a,
                owner=f"{a}_owner{i}_orig",
                method=m,
                child="q4",
                auc=1.0 if m == MAIN else 0.5,
            )
            for d, a, i, m in product(DATA, ARCH, range(8), METHODS)
        ]
    )
    check(claims(synthetic)["joint_primary_criterion"], "Positive declaration control")
    synthetic.loc[synthetic.method == "it", "auc"] = 1.0
    check(not claims(synthetic)["joint_primary_criterion"], "Null comparator accepted")
    for d in DATA:
        expected_ledger(d, 10)
    # Source-level integration with exactly the registered role counts.
    # All streams collide, so the truth is known without a production scorer.
    ledger = expected_ledger(319, 12)
    source = 147
    check(ledger[source]["tag"] == "res_owner0_orig", "Architecture boundary")
    pub = np.zeros((310, 6, 8, 16), dtype=np.int8)
    arrays = dict(pool=np.arange(8), label=np.zeros(8, int))
    selections, saved = [], {f"{source}_dual_4": w}
    for method, seed in PLANS:
        index = (
            np.random.default_rng(seed).permutation(8)[:4] if method in BASE else np.arange(4)
        )
        key = f"{source}_4_{method}_{seed}"
        selections.append(
            dict(
                arch="res",
                owner="res_owner0_orig",
                key=key,
                method=method,
                seed=seed,
                clips=" ".join(map(str, index)),
                unique=4,
                margin=0,
                upper=0.0,
            )
        )
        saved[key + "_nominal"] = np.full((310, 6), float(method in ("sac", "it")))
    lookup = pd.DataFrame(selections).set_index(["owner", "method", "seed"]).sort_index()
    rows, cert, _ = analyze_source(pub, ledger, source, lookup, saved, arrays, 319)
    check(
        len(rows) == len(PLANS) * 48
        and cert["gap"] == 0
        and all(row["auc"] == 0.5 and row["fpr"] == row["tpr"] == 0 for row in rows),
        "Full-role collision",
    )
    saved[f"{source}_4_optimal_diff_731_nominal"][309, 5] += 1
    try:
        analyze_source(pub, ledger, source, lookup, saved, arrays, 319)
    except AssertionError:
        pass
    else:
        raise AssertionError("Corrupt off-panel model score accepted")
    print(
        "PASS synthetic filters, bounds, signed controls, decoder, comparators, threshold, claims"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--inputs-only", action="store_true")
    p.add_argument(
        "--report", type=Path, help="New output directory, created only after all checks pass"
    )
    args = p.parse_args()
    if args.selftest:
        if args.root or args.inputs_only or args.report:
            p.error("--selftest is a standalone in-memory check")
        selftest()
        return
    if not args.root:
        p.error("Provide experiment directory or --selftest")
    report, table = run(args.root, args.inputs_only)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.report:
        args.report.mkdir(parents=True, exist_ok=False)
        if table is not None:
            table.sort_values(KEY).to_csv(args.report / "nominal_k4.csv", index=False)
        (args.report / "audit.json").write_text(text + "\n", encoding="utf-8")
        print("Checks passed. See", args.report)
    else:
        print(text)


if __name__ == "__main__":
    main()
