"""Train and transform classifiers, then record replay and utility decisions."""

import time, json, copy
import torch
import numpy as np
from models import augment, windows, infer, seed_all, fit, net, modify
from integrity import digest


def save(path, d):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2))
    tmp.replace(path)


def record(k, out, arr, cfg):
    sub = out / str(k)
    sub.mkdir()
    data, samples, meta = arr
    if cfg.get("mount"):
        data = (*data[:3], augment(samples, meta))
    x, y, t, natural = [
        torch.as_tensor(a, device="cuda", dtype=torch.long if i == 1 else torch.float32)
        for i, a in enumerate(data)
    ]
    hz = meta["hz"]
    c = meta["c"]
    w = windows(natural, hz)
    # Same samples replayed with a 10-degree rotation about the sensor z axis.
    raw = torch.tensor(samples["replay"], device="cuda")
    angle = np.pi / 18
    rot = torch.tensor(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        device="cuda",
        dtype=torch.float32,
    )
    rx = (rot @ raw - torch.tensor(meta["mean"], device="cuda")[None, :, None]) / torch.tensor(
        meta["std"], device="cuda"
    )[None, :, None]
    rw = windows(rx, hz)
    # Repeating any phase-zero window five times creates a 10 s input.
    # A 2 s period has 5 distinct strides at 400 ms. Preserve both start phases.
    cycle = (
        w[:, 0]
        .reshape(-1, 3, hz * 2)
        .repeat(1, 1, 2)
        .unfold(2, 2 * hz, hz // 5)[:, :, :10]
        .permute(0, 2, 1, 3)
        .contiguous()
    )
    np.savez_compressed(sub / "replay.npz", **samples)
    save(sub / "meta.json", meta)
    models = []
    pred = []
    test = []
    repeated = []
    rotated = []

    def emit(m, arch, role, i, child, loss, seed, start):
        tag = f"{arch}_{role}{i}_{child}"
        path = sub / (tag + ".pt")
        torch.save(m.state_dict(), path)
        pred.append(infer(m, w))
        test.append(infer(m, t))
        rotated.append(infer(m, rw))
        if cfg["repeat"]:
            repeated.append(infer(m, cycle).reshape(len(w), 20, 5, 2))
        d = dict(
            tag=tag,
            arch=arch,
            role=role,
            i=i,
            child=child,
            seed=seed,
            sha=digest(path),
            params=sum(v.numel() for v in m.parameters()),
            wall_s=time.monotonic() - start,
            loss=loss,
        )
        models.append(d)
        save(sub / "models.json", models)
        print(k, tag, len(models), flush=True)

    for ai, a in enumerate(cfg["arch"]):
        for ri, (role, num) in enumerate(cfg["roles"].items()):
            if a == "sep":
                if role != "neg":
                    continue
                num = 16
            for i in range(num):
                seed = cfg["seed"] + int(k) * 10000 + ai * 2000 + ri * 100 + i
                st = time.monotonic()
                seed_all(seed)
                m, loss = fit(net(a, c).cuda(), x, y, seed, cfg["epochs"], 0.003)
                emit(m, a, role, i, "orig", loss, seed, st)
                if role != "owner":
                    continue
                for ci, child in enumerate(cfg["children"]):
                    ss = seed + 1000 + ci * 50
                    st = time.monotonic()
                    loss = []
                    if child == "ft":
                        z, loss = fit(copy.deepcopy(m), x, y, ss, 4, 0.0007, subset=True)
                    elif child == "short":
                        z, loss = fit(copy.deepcopy(m), x, y, ss, 1, 0.0004, subset=True)
                    elif child == "distill":
                        seed_all(ss)
                        z, loss = fit(
                            net("sep", c).cuda(), x, y, ss, cfg["epochs"], 0.003, teacher=m
                        )
                    else:
                        z = modify(m, child, ss)
                    emit(z, a, role, i, child, loss, ss, st)
                    del z
    args = dict(raw=np.stack(pred), test=np.stack(test), rotated=np.stack(rotated))
    if cfg["repeat"]:
        args.update(repeat=np.stack(repeated))
    assert args["raw"].shape == (len(models), len(w), 2, 20) and all(
        v.min() >= 0 and v.max() < c for v in args.values()
    )
    np.savez_compressed(sub / "labels.npz", **args)
    save(sub / "complete.json", {f.name: digest(f) for f in sub.glob("*") if f.suffix != ".pt"})
