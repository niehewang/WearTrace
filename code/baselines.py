"""Equal-duration label-stream comparators for WearTrace.

The four adaptations use native labels for selection. Only development
models enter select(). The evaluator supplies firmware-specific responses.

select(name, y, ref, peer, k, seed) -> int64[k]
    Native labels y, ref [N,T], development models peer [P,N,T].
score(name, y, ref, obs, *, selection_ref=None) -> float64[B]
    Selected y, ref [k,T], device labels obs [B,k,T]. When ref is a
    postprocessed template, pass the *native* owner labels as selection_ref
    for AKH. This keeps the tested mask fixed across fitted configurations.
"""

import numpy as np


NAMES = ("akh", "fbi", "sac", "it", "random", "fbi_greedy", "mean")
_ALIASES = {
    "sac_normal": "sac",
    "informative_triggers": "it",
    "fbi_50": "fbi",
    "fbi_50/50": "fbi",
    "uniform": "random",
    "mean_disagreement": "mean",
}


def _method(name):
    key = name.lower().strip().replace("-", "_").replace(" ", "_")
    key = _ALIASES.get(key, key)
    if key not in (*NAMES, "fbi_all"):
        raise ValueError(f"Unknown comparator {name!r}")
    return key


def _arr(x, name, dim):
    a = np.asarray(x)
    if a.ndim != dim or a.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a {dim}-D array of integer labels")
    return a


def _check_inputs(y, ref):
    y, ref = _arr(y, "y", 2), _arr(ref, "ref", 2)
    if not y.size or y.shape != ref.shape:
        raise ValueError("y and ref must have matching nonempty [clips, ticks] shape")
    return y, ref


def _balanced(errors, ticks, k, order):
    """FBI 50/50 approximation. Select whole clips without replacement."""
    delta = (2 * errors - ticks)[order]
    available = np.ones(order.size, dtype=bool)
    out = np.empty(k, dtype=np.int64)
    imbalance = 0
    for step in range(k):
        cost = np.abs(delta + imbalance)
        cost[~available] = np.iinfo(cost.dtype).max
        idx = cost.argmin()
        available[idx] = False
        imbalance += delta[idx]
        out[step] = order[idx]
    return out


def _eliminate(different, k, order):
    """FBI Eq. 7 for a singleton target, positive branch, fixed budget.

    Non-adaptive: follow the owner's answer, with each response a tuple.
    Once no live peer can be eliminated by any unused clip, restart a
    pass on the remaining clips. Score by agreement for open-set tests.
    """
    different = different[:, order]
    live = np.ones(different.shape[0], dtype=bool)
    available = np.ones(order.size, dtype=bool)
    out = np.empty(k, dtype=np.int64)
    for step in range(k):
        gain = different[live].sum(axis=0)
        if not np.any(gain[available]):
            live[:] = True
            gain = different.sum(axis=0)
        gain[~available] = -1
        idx = gain.argmax()
        available[idx] = False
        live &= ~different[:, idx]
        out[step] = order[idx]
    return out


def _informative(ref, peer, k, order):
    """Zhang et al. Algorithms 1–2, with a full clip as one discrete symbol.

    H(next | prefix) = (sum_g n_g log2(n_g) -
                        sum_{g,r} n_gr log2(n_gr)) / P.
    Partial response groups partition the owner and development peers.
    """
    bank = np.concatenate((ref[None], peer), axis=0)
    p, n, t = bank.shape
    # Equality of raw fixed-width integer rows exactly matches tuple equality.
    rows = np.ascontiguousarray(bank).view(np.dtype((np.void, bank.itemsize * t)))
    sym = np.unique(rows.ravel(), return_inverse=True)[1].reshape(p, n)
    # Count histograms within the surviving groups via collision tests:
    # sum_{g,r} n_gr log2(n_gr) == sum_m log2(n_{g(m),r(m)}).
    groups = [np.arange(p)]
    chosen = np.zeros(n, dtype=bool)
    out = np.empty(k, dtype=np.int64)
    logs = np.log2(np.arange(1, p + 1, dtype=np.float64))
    for step in range(k):
        if not groups:  # All remaining gains equal 0.
            out[step:] = order[~chosen[order]][: k - step]
            break
        loss = np.zeros(n, dtype=np.float64)
        for group in groups:
            matches = sym[group]
            for member in matches:
                loss += logs[(member == matches).sum(axis=0) - 1]
        # Round only at floating arithmetic noise so equal partitions tie.
        loss = np.round(loss / p, 12)
        loss[chosen] = np.inf
        idx = order[loss[order].argmin()]
        out[step] = idx
        chosen[idx] = True
        next_groups = []
        for group in groups:
            col = sym[group, idx]
            for key in np.unique(col):
                subset = group[col == key]
                if subset.size > 1:
                    next_groups.append(subset)
        groups = next_groups
    return out


def select(name, y, ref, peer, k, seed):
    """Return k distinct clip indices, with seeded, deterministic tie breaks."""
    name = _method(name)
    y, ref = _check_inputs(y, ref)
    n, t = y.shape
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or not 1 <= k <= n
    ):
        raise ValueError("k must be an integer in [1,N]")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n).astype(np.int64, copy=False)
    if name in ("random", "sac", "fbi_all"):
        return order[:k].copy()
    if name == "akh":
        # Uniform permutation of errors; pay once for the enclosing clip.
        errors = np.flatnonzero((ref != y).ravel()) // t
        rng.shuffle(errors)
        joined = np.concatenate((errors, order))
        return joined[np.sort(np.unique(joined, return_index=True)[1])[:k]].astype(np.int64)
    if name == "fbi":
        return _balanced((ref != y).sum(axis=1, dtype=np.int64), t, k, order)
    peer = _arr(peer, "peer", 3)
    if not peer.shape[0] or peer.shape[1:] != ref.shape:
        raise ValueError("A nonempty [P,N,T] development bank is required")
    if name == "it":
        return _informative(ref, peer, k, order)
    if name == "fbi_greedy":
        return _eliminate((peer != ref).any(axis=2), k, order)
    # mean: all clips have the same duration and the same number of peers.
    disagreement = (peer != ref).sum(axis=(0, 2), dtype=np.int64)
    return order[np.argsort(-disagreement[order], kind="stable")[:k]]


def _xlogx(x):
    return x * np.log(np.where(x > 0, x, 1.0))


def _fbi(x, z):
    """FBI Eqs. 17, 24, k=1. Zero entropy yields no evidence."""
    n = x.size
    a = int(x.sum())
    if a == 0 or a == n:
        return np.zeros(z.shape[0], dtype=np.float64)
    b = z.sum(axis=1)
    both = z[:, x].sum(axis=1)
    hx = -(_xlogx(a / n) + _xlogx((n - a) / n))
    hz = -(_xlogx(b / n) + _xlogx((n - b) / n))
    hxz = -sum(_xlogx(cell / n) for cell in (both, a - both, b - both, n - a - b + both))
    minimum = np.minimum(hx, hz)
    result = np.divide(hx + hz - hxz, minimum, out=np.zeros_like(hz), where=minimum > 0)
    return np.clip(result, 0.0, 1.0)


def _pair_counts(columns):
    """Per row, return the number of ordered pairs of equal symbols, diagonal included."""
    b, n = columns.shape
    # One sort per row. Memory is linear in the response count even with
    # arbitrary class IDs, and never depends on the largest label value.
    a = np.sort(columns, axis=1)
    boundary = np.ones((b, n), dtype=bool)
    boundary[:, 1:] = a[:, 1:] != a[:, :-1]
    starts = np.flatnonzero(boundary)
    widths = np.diff(starts, append=b * n).astype(np.int64)
    return np.add.reduceat(
        widths * widths, np.cumsum(boundary.sum(axis=1)) - boundary.sum(axis=1)
    )


def _sac(x, z):
    """SAC-normal, Eqs. 1–5, one-hot cosine, epsilon=0.

    sum |Gx-Gz| = sum_i n_i(x)^2 + sum_j n_j(z)^2 - 2 sum_ij n_ij^2
    for the contingency table of labels on all selected ticks.
    """
    n = x.size
    _, ix, nx = np.unique(x, return_inverse=True, return_counts=True)
    ix = ix.reshape(-1)
    # Dense remapping supports negative/sparse labels with no value-dependent
    # memory use. A joint ID is used only for equality tests.
    iz = np.unique(z.ravel(), return_inverse=True)[1].reshape(z.shape)
    joint = iz * nx.size + ix
    errors = np.square(nx.astype(np.int64)).sum() + _pair_counts(iz) - 2 * _pair_counts(joint)
    return 1.0 - errors / (n * n)


def score(name, y, ref, obs, *, selection_ref=None):
    """Per-candidate similarity in [0,1]. A score is not an ownership verdict.

    For AKH, selection_ref fixes the native error mask if ref is a fitted
    firmware template. No mistakes => no AKH evidence; return equal zeros.
    """
    name = _method(name)
    y, ref = _check_inputs(y, ref)
    obs = _arr(obs, "obs", 3)
    if obs.shape[1:] != y.shape:
        raise ValueError("obs must have shape [B,k,T] matching y and ref")
    if selection_ref is not None:
        selection_ref = _arr(selection_ref, "selection_ref", 2)
        if selection_ref.shape != y.shape:
            raise ValueError("selection_ref must have the same shape as y")
    x = ref.ravel()
    target = y.ravel()
    if name == "akh":
        native = x if selection_ref is None else selection_ref.ravel()
        mask = native != target
        if not mask.any():
            return np.zeros(obs.shape[0], dtype=np.float64)
    out = np.empty(obs.shape[0], dtype=np.float64)
    # Bound transient storage even if comparing thousands of device streams.
    batch = max(1, 262144 // x.size)
    for start in range(0, obs.shape[0], batch):
        end = min(start + batch, obs.shape[0])
        z = obs[start:end].reshape(end - start, x.size)
        if name in ("fbi", "fbi_all"):
            out[start:end] = _fbi(x == target, z == target)
        elif name == "sac":
            out[start:end] = _sac(x, z)
        elif name == "akh":
            out[start:end] = (z[:, mask] == x[mask]).mean(axis=1)
        else:
            out[start:end] = (z == x).mean(axis=1)
    return out
