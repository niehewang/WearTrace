"""All estimators use the same filtered streams."""

import numpy as np
from margin import check, choose, publish


def contrast(ref, shadow, bank):
    # [g,j,clip], [g,peer,h,clip]. Leave one out only in peer contrast.
    good = (shadow == ref[None]).sum(-1) - sum((shadow == p).sum(-1) for p in bank) / len(bank)
    bad = []
    for g, t in enumerate(ref):
        d = (bank == t).sum(-1)
        freq = sum((bank == p[g]).sum(-1) for p in bank)
        bad.append(d - (freq - (bank == bank[:, g : g + 1]).sum(-1)) / (len(bank) - 1))
    a = (good.transpose(1, 0, 2)[:, :, None, None, :] - np.array(bad)[:, None]).reshape(
        -1, ref.shape[1]
    )
    return a, good


def contrast_score(obs, ref, bank, s):
    a = obs[:, :, s]
    return np.stack(
        [
            len(bank) * (a == r[s]).sum((-1, -2))
            - sum((a == p[g, s]).sum((-1, -2)) for p in bank)
            for g, r in enumerate(ref)
        ],
        axis=-1,
    ).max(-1)


def repeat_score(rep, ref, peer, srci, kmax):
    # Select 2s anchors by disagreement before observing the suspect, and replay each 5 times.
    err = (peer != ref).sum(0)
    order = np.argsort(-err.max(1), kind="stable")[:kmax]
    pos = err[order].argmax(1)
    tiled = np.tile(rep[:, order, pos].transpose(0, 1, 3, 2), (1, 1, 1, 4))
    return publish(tiled), order, pos


def verify():
    check()
    rng = np.random.default_rng(19)
    ref = rng.integers(0, 3, (2, 5, 4))
    bank = rng.integers(0, 3, (3, 2, 5, 4))
    sh = rng.integers(0, 3, (2, 2, 5, 4))
    a, good = contrast(ref, sh, bank)

    def val(row, dev, g):
        return sum(
            int(w == t) - sum(int(w == d) for d in v) / len(v)
            for w, t, v in zip(
                row.flatten(), ref[g].flatten(), dev[:, g].reshape(len(dev), -1).T
            )
        )

    test = [
        val(x[g], bank, g) - val(o[hh], np.delete(bank, i, 0), g)
        for g in range(2)
        for x in sh
        for i, o in enumerate(bank)
        for hh in range(2)
    ]
    assert np.allclose(a.sum(-1), test)
    assert np.allclose(
        contrast_score(sh, ref, bank, np.arange(5)) / 3,
        [[max(val(o, bank, g) for g in range(2)) for o in s] for s in sh],
    )
    assert np.allclose(contrast(ref, sh, np.stack([ref, ref]))[0], 0)
    assert np.array_equal(choose(np.zeros((6, 5)), 4), np.arange(4))
    print("PASS: direct contrast and leave-one-out, collision, ties and margin")
