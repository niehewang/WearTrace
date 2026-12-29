"""Evaluate equal-duration methods and controls under a common firmware model."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import hashlib, json, time
import numpy as np
import pandas as pd
from baselines import NAMES, select
from contrast import contrast, contrast_score, repeat_score, verify
from margin import auc, baseline_score, build, choose, ids, load, ours, publish


def check_files(root):
    checks = json.loads((root / "complete.json").read_text())
    for fn, h in checks.items():
        assert hashlib.sha256((root / fn).read_bytes()).hexdigest() == h


def native(z):
    return np.concatenate([publish(row) for row in np.array_split(z, max(1, len(z) // 6))])


def counter(raw, c):
    counts = np.zeros((*raw.shape[:-1], c), "i2")
    prev = raw[..., 0].copy()
    out = []
    for j in range(20):
        candidate = raw[..., j]
        counts = np.maximum(0, counts + 2 * (candidate[..., None] == np.arange(c)) - 1)
        hit = np.take_along_axis(counts, candidate[..., None], axis=-1)[..., 0] >= 3
        prev = np.where(hit, candidate, prev)
        if j >= 4:
            out.append(prev)
    return np.stack(out, -1).transpose(0, 2, 1, 3)


def strong_mean(a, k):
    return np.argsort(-a.mean(0), kind="stable")[:k]


def evaluate_one(root, folder, all_conditions=True):
    check_files(root)
    models, meta, z, pool = load(root)
    pub = native(z["raw"])
    rot = native(z["rotated"])
    aug = {"nominal": pub, "offset": rot}
    if all_conditions:
        jitter = pub.copy()
        jitter[:, :, 1::2] = pub[:, [1, 0, 3, 2, 5, 4], 1::2]
        aug.update(jitter=jitter, counter=counter(z["raw"], meta["c"]))
    y = np.repeat(pool["label"][:, None], 16, axis=1)
    utility = pd.DataFrame(
        [
            dict(
                dataset=root.name,
                model=v["tag"],
                arch=v["arch"],
                role=v["role"],
                child=v["child"],
                params=v["params"],
                accuracy=(pred == pool["test_y"]).mean(),
                macro=np.mean(
                    [(pred[pool["test_y"] == c] == c).mean() for c in np.unique(pool["test_y"])]
                ),
            )
            for v, pred in zip(models, z["test"])
        ]
    )
    utility.to_csv(folder / (root.name + "-utility.csv"), index=False)
    print(
        root.name,
        "source mean and range",
        utility.query("role=='owner' and child=='orig'")
        .accuracy.describe()
        .loc[["mean", "min", "max"]]
        .to_dict(),
    )
    ks = [1, 2, 4, 8, 12] if all_conditions else [4]
    top = max(ks)
    results = []
    arrays = {}
    selections = []
    for src in ids(models, "owner", children=["orig"]):
        m = models[src]
        arch = m["arch"]
        i = m["i"]
        peer = ids(models, "peer", arch)
        neg = ids(models, "neg", arch)
        cal = ids(models, "cal", arch)
        sh = ids(models, "owner", arch, i, ["p20", "p35", "q5", "short"])
        pos = ids(
            models, "owner", arch, i, ["orig", "q4", "p30", "ft", "distill", "n10", "p50", "q8"]
        )
        ref = pub[src]
        bank = pub[peer]
        assert len(sh) == 4 and len(peer) >= 2 and len(neg) > 1 and len(cal) > 1
        mat, rad = build(ref, pub[sh], bank)
        con, _ = contrast(ref, pub[sh], bank)
        plans = {
            "margin": choose(mat, top),
            "contrast": choose(con, top),
            "recorded": choose(mat[:, : meta["base_n"]], top),
            "gap": choose(build(ref, ref[None], bank)[0], top),
            "signedmean": strong_mean(mat, top),
            "conmean": strong_mean(con, top),
        }
        rep, selr, anchors = repeat_score(
            z["repeat"], z["raw"][src, :, 0], z["raw"][peer, :, 0], src, top
        )
        if all_conditions:
            from solver import solve

            opt = solve(mat, ks)
            for key in ks:
                assert opt[key]["lower"] >= mat[:, plans["margin"][:key]].sum(1).min()
                arrays[f"{src}_dual_{key}"] = opt[key]["weights"]
        for k in ks:

            def log(method, s, fn, seed=731, periodic=False):
                idx = selr[:k] if periodic else s
                key = f"{src}_{k}_{method}_{seed}"
                base = dict(
                    dataset=int(root.name),
                    arch=arch,
                    owner=m["tag"],
                    method=method,
                    k=k,
                    seed=seed,
                )
                margin = None if periodic else int(mat[:, s].sum(1).min())
                uni = int(len(np.unique(pool["pool"][idx])))
                selections.append(
                    dict(
                        **base,
                        key=key,
                        margin=margin,
                        unique=uni,
                        clips=" ".join(map(str, idx)),
                        anchors=" ".join(map(str, anchors[:k])) if periodic else "",
                        upper=opt[k]["upper"] if all_conditions else None,
                    )
                )
                for scenario, obs in ({"nominal": rep} if periodic else aug).items():
                    if scenario != "nominal" and k != 4:
                        continue
                    sc = fn(obs)
                    assert sc.shape == obs.shape[:2] and np.isfinite(sc).all()
                    arrays[key + "_" + scenario] = sc
                    if scenario == "nominal":
                        threshold = float(sc[cal].max())
                    nm = sc[neg]
                    cp = sc[pos]
                    wa = auc(cp.min(1), nm.max(1))
                    anyfa = (nm.max(1) > threshold).mean()
                    for g in range(sc.shape[1]):
                        av = auc(cp[:, g], nm[:, g])
                        fp = (nm[:, g] > threshold).mean()
                        for at, j in enumerate(pos):
                            results.append(
                                dict(
                                    **base,
                                    scenario=scenario,
                                    child=models[j]["child"],
                                    firm=g,
                                    auc=av[at],
                                    tpr=int(cp[at, g] > threshold),
                                    fpr=fp,
                                    fa_any=anyfa,
                                    worst_auc=wa[at],
                                    margin=margin,
                                    unique=uni,
                                    threshold=threshold,
                                    score=cp[at, g],
                                )
                            )

            for tag, seq in plans.items():
                s = seq[:k]
                for kind in (
                    ["global", "plain", "raw", "local", "mixed"]
                    if tag == "margin"
                    else ["global", "plain"]
                ):
                    log(tag + "_" + kind, s, lambda o: ours(o, ref, s, rad, kind))
                log(tag + "_diff", s, lambda o: contrast_score(o, ref, bank, s))
            if all_conditions:
                s = np.asarray(opt[k]["sel"])
                for kind in ("global", "plain", "raw", "mixed", "local"):
                    log("optimal_" + kind, s, lambda o: ours(o, ref, s, rad, kind))
                log("optimal_diff", s, lambda o: contrast_score(o, ref, bank, s))
            s = np.arange(k)
            log("period", s, lambda o: ours(o, o[src], s, rad, "plain"), periodic=True)
            log(
                "period_tail",
                s,
                lambda o: -(o[:, :, :, -1][:, :, None, :k] != o[src, None, None, :, :k, -1])
                .sum(-1)
                .min(-1),
                periodic=True,
            )
            for seed in (731, 732, 733):
                for name in NAMES:
                    s = select(name, y, ref[0], bank[:, 0], k, seed)
                    log(name, s, lambda o: baseline_score(name, y, ref, o, s), seed)
                    if name in ["akh", "fbi", "sac", "it", "mean"]:
                        log(
                            name + "_raw",
                            s,
                            lambda o: baseline_score(name, y, ref, o, s, False),
                            seed,
                        )
                        log(name + "_global", s, lambda o: ours(o, ref, s, rad), seed)
                        log(name + "_diff", s, lambda o: contrast_score(o, ref, bank, s), seed)
        print("done", m["tag"], time.ctime(), flush=True)
        np.savez_compressed(folder / (root.name + "-" + str(src) + "-scores.npz"), **arrays)
        arrays.clear()
    pd.DataFrame(selections).to_csv(folder / (root.name + "-selections.csv"), index=False)
    return pd.DataFrame(results)


def selftest():
    verify()
    assert np.array_equal(strong_mean(np.array([[2, 3, 1], [0, 0, 1]]), 2), [1, 0])
    arr = np.array([[[[0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]]])
    assert counter(arr, 2)[0, 0, 0].tolist() == [0] + [1] * 7 + [0] * 8
    assert np.array_equal(
        native(np.tile(arr, (12, 4, 2, 1))), publish(np.tile(arr, (12, 4, 2, 1)))
    )
    n = np.array([[0.0, 1], [2.0, 0.0]])
    assert auc(np.array([1.5, 2]), n.max(1)).tolist() == [0.5, 0.75]
    print("PASS thresholds, rank, plurality, lag and label controls")


if __name__ == "__main__":
    selftest()
