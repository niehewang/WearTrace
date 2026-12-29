"""Check sampling, rotations and synthetic CUDA training before fitting."""

import torch
import numpy as np
from models import seed_all, windows, partition, augment, net, fit, infer, modify


def run_tests():
    seed_all(191)
    for hz in [20, 25, 50]:
        a = torch.arange(2 * 3 * hz * 10, dtype=torch.float32, device="cuda").reshape(
            2, 3, hz * 10
        )
        w = windows(a, hz)
        assert w.shape == (2, 2, 20, 3, 2 * hz)
        for t in [0, 7, 19]:
            for p in [0, 1]:
                off = (2 * t + p) * hz // 5
                assert torch.equal(w[:, p, t], a[:, :, off : off + 2 * hz])
        cycle = (
            w[:, 0]
            .reshape(-1, 3, hz * 2)
            .repeat(1, 1, 2)
            .unfold(2, 2 * hz, hz // 5)[:, :, :10]
            .permute(0, 2, 1, 3)
        )
        for j in range(10):
            assert torch.equal(cycle[7, j], torch.roll(w[0, 0, 7], -j * (hz // 5), -1))
    toy = dict(
        hz=20,
        x=np.arange(10 * 2400 * 3, dtype="f").reshape(-1, 3),
        y=np.tile(np.repeat([0, 1], 1200), 10),
        sub=np.repeat(np.arange(10), 2400),
        seq=np.repeat(np.arange(20), 1200),
    )
    z, s, meta = partition(toy, 319, 100)
    assert meta["pool_n"] == 24 and meta["test_n"] == 584 and meta["train_n"] == 1752
    before = s["replay"].copy()
    aug = augment(s, meta)
    assert len(aug) == 312 and np.allclose(aug[:24], z[3])
    assert np.allclose(
        np.linalg.norm(before, axis=1), np.linalg.norm(s["replay"][48:72], axis=1)
    )
    assert np.allclose(
        s["replay"][24, 1], before[0, 1] * np.sqrt(0.75) - 0.5 * before[0, 2], atol=1e-4
    )
    assert all(toy["seq"][i] == toy["seq"][i + 199] for i in s["pool"])
    try:
        partition(dict(toy, x=toy["x"][:-1]), 319, 100)
    except AssertionError:
        pass
    else:
        raise ValueError("malformed size accepted")
    for a in ["cnn", "res", "sep"]:
        m = net(a, 3).cuda()
        x = torch.randn(32, 3, 50, device="cuda")
        y = torch.arange(32, device="cuda") % 3
        m, _ = fit(m, x, y, 89, 1, 0.002)
        assert infer(m, x).shape == (32,)
        fixed = infer(m, x)
        for child in ["q4", "p20", "n5"]:
            t = modify(m, child, 91)
            assert np.array_equal(fixed, infer(m, x))
            v = next(t.parameters())
            if child == "p20":
                assert int((v == 0).sum()) == int(0.2 * v.numel())
            if child == "q4":
                assert len(torch.unique(v[0])) <= 15
    print(
        "synthetic windows, tiling, subject split, count, invalid size, optimizer, variants OK"
    )
