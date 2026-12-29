"""Reproducible short-window classifiers. Only the training participants enter normalization."""

import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def partition(data, key, salt):
    hz = int(data["hz"])
    x = data["x"]
    y = data["y"]
    s = data["sub"]
    seq = data["seq"]
    assert x.shape == (len(y), 3) and len(y) == len(s) == len(seq) and np.isfinite(x).all()
    assert np.array_equal(np.unique(y), np.arange(y.max() + 1))
    people = np.random.default_rng(salt + int(key)).permutation(np.unique(s))
    n = max(1, round(0.2 * len(people)))
    train, audit, test = people[2 * n :], people[n : 2 * n], people[:n]
    assert not (set(train) & set(audit) or set(train) & set(test) or set(test) & set(audit))
    cuts = np.r_[
        0,
        1 + np.where((seq[1:] != seq[:-1]) | (s[1:] != s[:-1]) | (y[1:] != y[:-1]))[0],
        len(y),
    ]

    def starts(g, sec, step):
        return np.array(
            [
                j
                for l, r in zip(cuts, cuts[1:])
                if s[l] in g
                for j in range(l, r - sec * hz + 1, round(step * hz))
            ],
            dtype="i8",
        )

    train_i = starts(train, 2, 0.4)
    test_i = starts(test, 2, 0.4)
    pool = starts(audit, 10, 10)
    assert len(pool) >= 16 and len(test_i) > 50 and len(train_i) > 200
    assert np.array_equal(np.unique(y[train_i]), np.unique(y))
    fullpool = len(pool)
    rng = np.random.default_rng(salt + int(key) * 100)
    pool = rng.permutation(pool)[:384]
    mean = x[np.isin(s, train)].mean(axis=0, dtype=np.float64).astype("f")
    std = x[np.isin(s, train)].std(axis=0, dtype=np.float64).astype("f")
    assert std.min() > 0

    def cut(ids, size):
        return np.ascontiguousarray(
            x[ids[:, None] + np.arange(size)[None, :]].transpose(0, 2, 1)
        )

    def norm(z):
        return (z - mean[None, :, None]) / std[None, :, None]

    def flat(a):
        return list(map(int, a))

    meta = dict(
        train=flat(train),
        audit=flat(audit),
        test=flat(test),
        train_n=len(train_i),
        test_n=len(test_i),
        pool_total=fullpool,
        pool_n=len(pool),
        hz=hz,
        c=int(y.max()) + 1,
        mean=mean.tolist(),
        std=std.tolist(),
    )
    samples = dict(
        pool=pool,
        person=s[pool],
        seq=seq[pool],
        label=y[pool],
        replay=cut(pool, 10 * hz),
        test_i=test_i,
        test_y=y[test_i],
        test_sub=s[test_i],
        train_i=train_i,
    )
    return (
        (
            norm(cut(train_i, 2 * hz)),
            y[train_i],
            norm(cut(test_i, 2 * hz)),
            norm(samples["replay"]),
        ),
        samples,
        meta,
    )


class Unit(nn.Module):
    def __init__(self, w, d):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(w, w, 5, padding=2 * d, dilation=d, bias=False),
            nn.BatchNorm1d(w),
            nn.ReLU(),
            nn.Conv1d(w, w, 3, padding=1, bias=False),
            nn.BatchNorm1d(w),
        )

    def forward(self, x):
        return F.relu(self.f(x) + x)


def net(name, n):
    def block(a, b, k):
        return [
            nn.Conv1d(a, b, k, stride=2, padding=k // 2, bias=False),
            nn.BatchNorm1d(b),
            nn.ReLU(),
        ]

    if name == "cnn":
        layers = block(3, 32, 7) + block(32, 64, 5) + block(64, 96, 5)
    elif name == "res":
        layers = (
            block(3, 32, 7)
            + [Unit(32, 1)]
            + block(32, 64, 5)
            + [Unit(64, 2)]
            + block(64, 96, 3)
        )
    elif name == "sep":
        layers = block(3, 32, 9)
        for a, b in [(32, 64), (64, 96)]:
            layers.extend(
                [
                    nn.Conv1d(a, a, 7, stride=2, padding=3, groups=a, bias=False),
                    nn.BatchNorm1d(a),
                    nn.ReLU(),
                    nn.Conv1d(a, b, 1, bias=False),
                    nn.BatchNorm1d(b),
                    nn.ReLU(),
                ]
            )
    else:
        raise ValueError(name)
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.15), nn.Linear(96, n)
    )


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def fit(m, x, y, seed, epochs, lr, teacher=None, subset=False):
    seed_all(seed)
    n = len(y)
    m.train()
    if subset:
        sub = torch.randperm(n, device=x.device)[: n // 3]
        x = x[sub]
        y = y[sub]
        n = len(y)
    if teacher is not None:
        with torch.no_grad():
            soft = F.softmax(torch.cat([teacher(z) for z in x.split(512)]) / 3, 1)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    losses = []
    for ep in range(epochs):
        total = 0.0
        for idx in torch.randperm(n, device=x.device)[: 48 * 256].split(256):
            opt.zero_grad(set_to_none=True)
            z = m(x[idx])
            loss = F.cross_entropy(z, y[idx])
            if teacher is not None:
                loss = 0.2 * loss + 0.8 * 9 * F.kl_div(
                    F.log_softmax(z / 3, 1), soft[idx], reduction="batchmean"
                )
            loss.backward()
            opt.step()
            total = total + loss.detach() * len(idx)
        losses.append(float(total / min(n, 48 * 256)))
        sched.step()
    assert np.isfinite(losses).all()
    return m.eval(), losses


@torch.no_grad()
def modify(m, name, seed):
    seed_all(seed)
    q = copy.deepcopy(m)
    for x in q.parameters():
        if x.ndim < 2:
            continue
        if name.startswith("q"):
            mx = 2 ** (int(name[1:]) - 1) - 1
            scale = x.abs().amax(tuple(range(1, x.ndim)), keepdim=True).clamp_min(1e-9) / mx
            x.copy_((x / scale).round().clamp(-mx, mx) * scale)
        elif name.startswith("p"):
            mask = (
                x.abs().flatten().argsort(stable=True)[: int(x.numel() * int(name[1:]) / 100)]
            )
            x.view(-1)[mask] = 0
        elif name.startswith("n"):
            x.add_(torch.randn_like(x) * x.std() * (int(name[1:]) / 100))
        else:
            raise ValueError(name)
    return q.eval()


def windows(replay, hz):
    # Each ten-second replay exposes 20 native decisions, spaced by 400 ms.
    w = replay.unfold(2, 2 * hz, hz // 5)
    return w[:, :, :40].reshape(len(w), 3, 20, 2, 2 * hz).permute(0, 3, 2, 1, 4).contiguous()


def augment(samples, meta):
    matrices = [np.eye(3)]
    angles = [[0, 0]]
    for axis in range(3):
        i = (axis + 1) % 3
        j = (axis + 2) % 3
        for deg in [30, -30, 60, -60]:
            a = math.radians(deg)
            R = np.eye(3)
            R[i, i] = R[j, j] = math.cos(a)
            R[i, j] = -math.sin(a)
            R[j, i] = math.sin(a)
            matrices.append(R)
            angles.append([axis, deg])
    M = np.asarray(matrices, dtype="f")
    assert np.allclose(M @ M.transpose(0, 2, 1), np.eye(3), atol=2e-7) and np.allclose(
        np.linalg.det(M), 1
    )
    b = min(96, len(samples["pool"]))
    views = np.concatenate([R @ samples["replay"][:b] for R in M])
    assert np.array_equal(views[:b], samples["replay"][:b])
    samples["replay"] = views
    for key in ("pool", "person", "seq", "label"):
        samples[key] = np.tile(samples[key][:b], len(M))
    samples["mount"] = np.repeat(np.array(angles), b, axis=0)
    meta.update(base_n=b, mounts=angles, pool_n=len(views))
    return (
        (views - np.array(meta["mean"], "f")[None, :, None])
        / np.array(meta["std"], "f")[None, :, None]
    ).astype("f")


@torch.no_grad()
def infer(m, z):
    shp = z.shape
    return (
        torch.cat([m(x).argmax(1) for x in z.reshape(-1, *shp[-2:]).split(1024)])
        .reshape(shp[:-2])
        .to(torch.int8)
        .cpu()
        .numpy()
    )
