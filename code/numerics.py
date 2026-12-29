"""Read-only post-processing of saved responses."""

import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import itertools, sys
from pathlib import Path
import pandas as pd
import numpy as np
from evaluate import load, native, ids, auc
from crosscheck import design, certify

D = ["256", "319", "341", "507"]


def envelopes(table, traces):
    # g x tick x class, b x tick. Returned score units are integers.
    L = table.shape[1]
    local = table[:, np.arange(L)[None, :], traces]
    s = local.sum(-1)

    def increase(z):
        y = np.cumsum(np.sort(z, axis=-1)[..., ::-1], axis=-1)
        return np.pad(y, [(0, 0), (0, 0), (1, 0)])

    l = (s[..., None] - increase(local - table.min(-1)[:, None, :])).max(0)
    u = (s[..., None] + increase(table.max(-1)[:, None, :] - local)).max(0)
    return l, u


def validate():
    rng = np.random.default_rng(310)
    traces = np.array(list(itertools.product(range(3), repeat=4)))
    d = (traces[:, None] != traces[None]).sum(-1)
    for _ in range(25):
        T = rng.integers(-8, 9, (6, 4, 3))
        low, high = envelopes(T, traces)
        sc = np.array(
            [max(sum(int(vec[x]) for vec, x in zip(t, z)) for t in T) for z in traces]
        )
        for r in range(5):
            assert np.all(low[:, r] <= np.where(d <= r, sc[None], 10000).min(-1))
            assert np.array_equal(high[:, r], np.where(d <= r, sc[None], -10000).max(-1))
    print("Envelope brute force passed")


def rank(z, pos, neg):
    return float(np.mean([auc(z[pos, g], z[neg, g]) for g in range(z.shape[1])]))


def collect(p):
    rows = []
    rob = []
    seps = []
    person = []
    response = []
    cl = []
    for d in D:
        print("Collecting", d, flush=True)
        m, meta, z, x = load(p / "out" / d)
        sel = pd.read_csv(
            p / "analysis" / f"{d}-selections.csv",
            keep_default_na=False,
            float_precision="round_trip",
        )
        T = native(z["raw"])
        c = meta["c"]
        for j, model in enumerate(m):
            if model["role"] != "owner":
                continue
            test = z["test"][j]
            for h in np.unique(x["test_sub"]):
                idx = x["test_sub"] == h
                person.append(
                    dict(
                        dataset=d,
                        arch=model["arch"],
                        owner=model["i"],
                        child=model["child"],
                        person=h,
                        n=sum(idx),
                        acc=(test[idx] == x["test_y"][idx]).mean(),
                    )
                )
            for h in np.unique(x["test_y"]):
                idx = x["test_y"] == h
                cl.append(
                    dict(
                        dataset=d,
                        arch=model["arch"],
                        owner=model["i"],
                        child=model["child"],
                        label=h,
                        n=sum(idx),
                        recall=(test[idx] == h).mean(),
                    )
                )
        for src in ids(m, "owner", children=["orig"]):
            a = m[src]["arch"]
            i = m[src]["i"]
            name = m[src]["tag"]
            metaid = dict(dataset=d, arch=a, owner=name)
            sh = ids(m, "owner", a, i, ["p20", "p35", "q5", "short"])
            bank = ids(m, "peer", a)
            pos = ids(m, "owner", a, i, ["q4", "p30", "ft"])
            neg = ids(m, "neg", a)
            cal = ids(m, "cal", a)
            student = ids(m, "owner", a, i, ["distill"])
            sep = ids(m, "neg", "sep")
            assert len(sep) == 16 and len(student) == 1 and len(cal) == 19 and len(bank) == 8
            assert len(sh) == 4 and len(pos) == 3 and len(neg) == 24 and T.shape[1] == 6
            across, drift = design(T[src], T[sh], T[bank])
            se = sel.query("owner==@name")
            with np.load(p / "analysis" / f"{d}-{src}-scores.npz") as f:
                for r in se[
                    se.method.isin(
                        [
                            "optimal_diff",
                            "margin_diff",
                            "recorded_diff",
                            "gap_diff",
                            "signedmean_diff",
                            "mean_diff",
                            "contrast_diff",
                            "conmean_diff",
                        ]
                    )
                ].itertuples():
                    key = r.key + "_nominal"
                    sc = f[key]
                    tau = sc[cal].max()
                    s = np.array(list(map(int, str(r.clips).split())))
                    info = dict(**metaid, k=r.k, method=r.method, seed=r.seed)
                    entry = dict(
                        **info,
                        margin=int(float(r.margin)),
                        upper=r.upper,
                        unique=r.unique,
                        rotations=(x["mount"][s, 1] != 0).sum(),
                        dc=(sc[sh].min() - sc[bank].max()) / 8,
                        tau=tau / 8,
                        pass_min=sc[sh].min() / 8,
                        fail_max=sc[bank].max() / 8,
                        test_gap=(sc[pos].min() - sc[neg].max()) / 8,
                        auc=rank(sc, pos, neg),
                        accept=(sc[pos] > tau).mean(),
                        fa=(sc[neg].max(1) > tau).mean(),
                    )
                    if r.method == "optimal_diff":
                        q = certify(across, drift, f[f"{src}_dual_{r.k}"], s, r.upper)
                        assert q["lower"] == int(float(r.margin)) and len(s) == r.k
                        entry.update(integer_gap=q["gap"], midpoint_edits=q["midpoint_edits"])
                    if r.method == "optimal_diff" and r.k == 4:
                        lib = T[:, :, s].reshape(len(m), 6, -1)
                        tab = 8 * (lib[src, ..., None] == np.arange(c)) - (
                            lib[bank, ..., None] == np.arange(c)
                        ).sum(axis=0)
                        shift = lib.copy().reshape(len(m), 6, 4, 16)
                        shift[:, :, 1::2] = shift[:, [1, 0, 3, 2, 5, 4], 1::2].copy()
                        alt = envelopes(tab, shift.reshape(-1, 64))[0][:, 0].reshape(len(m), 6)
                        en = lib[np.r_[pos, neg]].reshape(-1, 64)
                        lo, hi = envelopes(tab, en)
                        assert np.array_equal(
                            lo[:, 0], sc[np.r_[pos, neg]].reshape(-1)
                        ) and np.array_equal(lo[:, 0], hi[:, 0])
                        entry.update(
                            alt_auc=rank(alt, pos, neg),
                            alt_tpr=(alt[pos] > tau).mean(),
                            alt_fpr=(alt[neg] > tau).mean(),
                            alt_fa=(alt[neg].max(1) > tau).mean(),
                            odd_rows=int((s % 2).sum()),
                        )
                        for l, ix in enumerate(np.r_[pos, neg]):
                            for h in range(6):
                                response.append(
                                    dict(
                                        **metaid,
                                        model=m[ix]["tag"],
                                        kind=m[ix]["child"] if l < 3 else "independent",
                                        firm=h,
                                        score=sc[ix, h] / 8,
                                        tau=tau / 8,
                                        gap=(sc[ix, h] - tau) / 8,
                                    )
                                )
                        for t in range(65):
                            rob.append(
                                dict(
                                    **metaid,
                                    edits=t,
                                    tp=(lo[:18, t] > tau).mean(),
                                    tn=(hi[18:, t] <= tau).mean(),
                                    simpletp=(lo[:18, 0] - 16 * t > tau).mean(),
                                    simpletn=(hi[18:, 0] + 16 * t <= tau).mean(),
                                )
                            )
                    rows.append(entry)
                for r in se.query("k==4").itertuples():
                    sc = f[r.key + "_nominal"]
                    tau = sc[cal].max()
                    seps.append(
                        dict(
                            **metaid,
                            method=r.method,
                            seed=r.seed,
                            sep_auc=rank(sc, student, sep),
                            src_auc=rank(sc, student, neg),
                            sep_worst=auc(sc[student].min(1), sc[sep].max(1))[0],
                            tpr=(sc[student] > tau).mean(),
                            sep_fpr=(sc[sep] > tau).mean(),
                            sep_fa=(sc[sep].max(1) > tau).mean(),
                        )
                    )
    dest = p / "numeric"
    dest.mkdir(exist_ok=True)
    for filename, body in [
        ("bounds", rows),
        ("stability", rob),
        ("students", seps),
        ("people", person),
        ("classes", cl),
        ("scores", response),
    ]:
        pd.DataFrame(body).to_csv(dest / (filename + ".csv"), index=False)
    df = pd.DataFrame(rows).query("method=='optimal_diff' & k==4")
    assert len(df) == 64
    print(df.describe().T.round(3))
    print(
        pd.DataFrame(rob)
        .query("edits in [0,1,2,4,8]")
        .groupby("edits")[["tp", "tn", "simpletp", "simpletn"]]
        .mean()
        .round(4)
    )
    print(
        pd.DataFrame(seps)
        .query("method in ['optimal_diff','akh','it','sac','fbi','signedmean_diff']")
        .groupby("method")[["sep_auc", "src_auc", "tpr", "sep_fpr"]]
        .mean()
        .round(4)
    )


if __name__ == "__main__":
    validate()
    if len(sys.argv) > 1:
        collect(Path(sys.argv[1]))
