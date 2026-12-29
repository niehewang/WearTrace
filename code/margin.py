"""Robust replay selection. Native bank [model, clip, phase, tick]."""

import numpy as np
from baselines import score
from pathlib import Path
import json


def firmware(z, width):
    q = np.lib.stride_tricks.sliding_window_view(z, width, axis=-1)[..., 5 - width :, :][
        ..., ::-1
    ]
    votes = (q[..., None, :] == q[..., :, None]).sum(axis=-1)
    return np.take_along_axis(q, votes.argmax(axis=-1)[..., None], axis=-1)[..., 0]


def publish(z):
    return np.concatenate([firmware(z, w).transpose(0, 2, 1, 3) for w in (1, 3, 5)], axis=1)


def auc(pos, neg):
    return ((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean(1)


def build(target, shadow, peer):
    g, n, t = target.shape
    d = np.array([(x != peer).sum(-1) for x in target]).reshape(g, -1, n)
    rad = (target[None] != shadow).sum(-1).transpose(1, 0, 2)
    return (d[:, :, None] - rad[:, None]).reshape(-1, n), rad


def choose(a, k, temp=2.0):
    a = a.astype(float)
    w = np.zeros(a.shape[0])
    order = []
    for step in range(k):
        cost = np.exp(-(w[:, None] + a) / temp).sum(0)
        cost[order] = np.inf
        j = cost.argmin()
        order.append(j)
        w += a[:, j]
    return np.asarray(order)


def distances(obs, template, sel):
    return np.stack([(obs[:, :, sel] != t[sel]).sum(-1) for t in template], 2)


def ours(obs, template, sel, rad, kind="global"):
    d = distances(obs, template, sel)
    r = rad[:, :, sel].sum(-1).max(1)
    if kind == "raw":
        return -d[:, :, 0].sum(-1)
    if kind == "plain":
        return -d.sum(-1).min(2)
    if kind == "local":
        return -d.min(2).sum(-1)
    if kind == "mixed":
        return -d.reshape(d.shape[0], d.shape[1], -1, 2, len(sel)).min(3).sum(-1).min(2)
    return -(d.sum(-1) - r).min(2)


def baseline_score(name, y, ref, obs, sel, matched=True):
    xx = obs[:, :, sel, :]
    dims = xx.shape
    flat = xx.reshape(-1, len(sel), xx.shape[-1])
    return (
        np.stack(
            [
                score(name, y[sel], t[sel], flat, selection_ref=ref[0, sel])
                for t in (ref if matched else ref[:1])
            ]
        )
        .max(0)
        .reshape(dims[:2])
    )


def load(root):
    root = Path(root)
    models = json.loads((root / "models.json").read_text())
    meta = json.loads((root / "meta.json").read_text())
    z = dict(np.load(root / "labels.npz"))
    pool = dict(np.load(root / "replay.npz"))
    assert len(models) == len(z["raw"]) and len(pool["pool"]) == z["raw"].shape[1]
    return models, meta, z, pool


def ids(models, role, arch=None, idx=None, children=None):
    return np.array(
        [
            j
            for j, v in enumerate(models)
            if v["role"] == role
            and (arch is None or v["arch"] == arch)
            and (idx is None or v["i"] == idx)
            and (children is None or v["child"] in children)
        ],
        int,
    )


def check():
    x = np.array([0, 0, 0, 1, 0, 1, 2, 1, 0])
    assert firmware(x, 3).tolist() == [0, 1, 2, 1, 0]
    rng = np.random.default_rng(276)
    for w in [1, 3, 5]:
        for row in rng.integers(0, 7, size=(20, 20)):
            raw = [row[j - w + 1 : j + 1][::-1].tolist() for j in range(4, len(row))]
            assert firmware(row, w).tolist() == [max(r, key=r.count) for r in raw]
    assert auc(np.array([0, 1, 2]), np.array([1])).tolist() == [0, 0.5, 1]
    target = np.zeros((2, 2, 3), int)
    peer = np.ones((1, 2, 2, 3), int)
    peer[0, 0, 0] = 0
    peer[0, 1, 1] = 0
    a, r = build(target, target[None], peer)
    assert a.shape == (4, 2) and a.sum(1).min() == 3
    assert choose(a, 2).tolist() == [0, 1]
    assert np.array_equal(ours(peer, target, [0, 1], r), [[-3, -3]])
    assert ours(target[None], target, [0, 1], r).max() == 0
    z = publish(np.zeros((4, 2, 2, 20), dtype=int))
    assert z.shape == (4, 6, 2, 16) and (z == 0).all()
    assert np.allclose(build(z[0], z[:1], z[1:])[0], 0)


if __name__ == "__main__":
    check()
    print("PASS")
