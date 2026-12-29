"""Deterministic exact-cardinality max-min clip selection with dual witnesses.

solve(a, ks)[k] returns sel, lower, upper and weights. The row matrix is the
*signed* contribution of each replay. No held-out decisions are needed.
For the integer count matrices in margin.build, dyadic dual weights make
the reported upper bound exactly recomputable in binary64.

No threaded BLAS calls: all matrix-vector contractions use unoptimized
einsum.
"""

import numpy as np


_DUAL_STEPS = 80
_SWEEPS = 3
_PAIR_LIMIT = 66
_Q = 1 << 32


def _dot(w, a):
    # The direct contraction is deterministic and does not dispatch to GEMV.
    return np.einsum("i,ij->j", w, a, optimize=False)


def _prefix(a, k):
    # Same arithmetic as margin.choose at temperature 2. Keep the optimizer
    # importable on its own (margin.py depends on the local evaluator).
    taken = np.zeros(a.shape[1], dtype=bool)
    total = np.zeros(a.shape[0])
    out = np.empty(k, dtype=np.int64)
    for i in range(k):
        z = -(total[:, None] + a) / 2.0
        with np.errstate(over="ignore", under="ignore"):
            cost = np.exp(z).sum(axis=0)
        # For atypically large entries all remaining costs may be inf.
        # The original argmin is retained whenever it is a valid new index.
        cost[taken] = np.inf
        j = cost.argmin()
        if taken[j]:
            offset = z.max(axis=0)
            cost = offset + np.log(np.exp(z - offset).sum(axis=0))
            cost[taken] = np.inf
            j = cost.argmin()
        taken[j] = True
        total += a[:, j]
        out[i] = j
    return out


def _simplex(w):
    # Largest-remainder rounding to nonnegative integer counts of 2^-32.
    scaled = w * (_Q / w.sum())
    counts = np.floor(scaled).astype(np.int64)
    missing = _Q - int(counts.sum())
    if missing:
        order = np.argsort(counts - scaled, kind="stable")
        counts[order[:missing]] += 1
    if np.any(counts < 0) or counts.sum() != _Q:
        raise ArithmeticError("Invalid simplex quantization")
    return counts / float(_Q)


def _dual(a, at, k, seed, single_row):
    """Exponentiated loss updates. Every returned dual candidate is feasible."""
    rows, n = a.shape
    best = np.inf
    best_w = None
    hits = np.zeros(n, dtype=np.int64)

    def observe(w, take_step=False):
        nonlocal best, best_w
        v = _dot(w, a)
        js = np.argsort(-v, kind="stable")[:k]
        val = v[js].sum()
        if val < best:
            best, best_w = val, w.copy()
        if take_step:
            hits[js] += 1
            return at[js].sum(axis=0)
        return None

    point = np.zeros(rows)
    point[single_row] = 1.0
    observe(point)
    s = at[seed].sum(axis=0)
    near = np.exp(-0.5 * (s - s.min()))
    observe(near / near.sum())

    log_w = np.zeros(rows)
    accum = np.zeros(rows)
    for turn in range(_DUAL_STEPS):
        w = np.exp(log_w - log_w.max())
        w /= w.sum()
        accum += w
        loss = observe(w, True)
        spread = np.ptp(loss)
        if spread == 0:
            # This top-k selection has identical payoff on every row.
            # The feasible primal and the current dual already coincide.
            return _simplex(best_w), np.argsort(-_dot(w, a), kind="stable")[:k]
        step = 2.5 / np.sqrt(1.0 + turn / 8.0)
        log_w -= step * ((loss - loss.min()) / spread)
        if (turn + 1) % 8 == 0:
            observe(accum / (turn + 1))
    # Frequent best responses provide a second, deterministic primal start.
    return _simplex(best_w), np.argsort(-hits, kind="stable")[:k]


def _improve(a, at, start):
    """At most three cyclic sweeps of strict best one-for-one exchanges."""
    sel = np.asarray(start, dtype=np.int64).copy()
    blocked = np.zeros(a.shape[1], dtype=bool)
    blocked[sel] = True
    total = at[sel].sum(axis=0)
    score = total.min()
    r = a.shape[0]
    for _ in range(_SWEEPS):
        changed = False
        for p, old in enumerate(sel):
            remain = total - at[old]
            # The minimum on only a subset of rows is an upper bound.
            # Screen cheaply, then verify every possible strict improver.
            if r > 32:
                active = np.argpartition(remain, 31)[:32]
                ceiling = (a[active] + remain[active, None]).min(axis=0)
                candidates = np.flatnonzero((ceiling > score) & ~blocked)
            else:
                candidates = np.flatnonzero(~blocked)
            if not len(candidates):
                continue
            best, idx = score, old
            for j in range(0, len(candidates), 64):
                subset = candidates[j : j + 64]
                values = (at[subset] + remain).min(axis=1)
                q = values.argmax()
                if values[q] > best:
                    best, idx = values[q], subset[q]
            if best > score:
                blocked[old] = False
                blocked[idx] = True
                sel[p] = idx
                total, score = remain + at[idx], best
                changed = True
        if not changed:
            break
    return sel


def _pairs(a, at, start):
    """Try bounded two-clip moves that can cross one-exchange plateaux.

    Each deletion pair gets up to 48 proposals. The 32 weakest residual
    constraints rank the proposals, but every accepted move is checked on
    *all* rows. No optimality guarantee relies on this shortlist.
    """
    from itertools import combinations, islice

    sel = start.copy()
    blocked = np.zeros(a.shape[1], dtype=bool)
    blocked[sel] = True
    total = at[sel].sum(axis=0)
    score = total.min()
    nweak = min(32, len(total))
    for p, q in islice(combinations(range(len(sel)), 2), _PAIR_LIMIT):
        remain = total - at[sel[p]] - at[sel[q]]
        critical = np.argsort(remain, kind="stable")[:nweak]
        gap = remain[critical]
        short = a[critical]
        weighted = _dot(np.exp(-0.5 * (gap - gap[0])), short)
        weighted[blocked] = -np.inf
        pool = np.argsort(-weighted, kind="stable")[:32]
        hardest = short[0].copy()
        hardest[blocked] = -np.inf
        pool = np.union1d(pool, np.argsort(-hardest, kind="stable")[:16])
        pool = pool[~blocked[pool]]
        left, right = np.triu_indices(pool.size, 1)
        u, v = pool[left], pool[right]
        ceiling = (gap[:, None] + short[:, u] + short[:, v]).min(axis=0)
        possible = np.flatnonzero(ceiling > score)
        if not len(possible):
            continue
        # Bound verification work independently of matrix shape.
        best = possible[np.argsort(-ceiling[possible], kind="stable")[:32]]
        values = (remain + at[u[best]] + at[v[best]]).min(axis=1)
        winner = values.argmax()
        if values[winner] > score:
            j = best[winner]
            blocked[sel[p]] = blocked[sel[q]] = False
            sel[p], sel[q] = u[j], v[j]
            blocked[u[j]] = blocked[v[j]] = True
            total, score = remain + at[u[j]] + at[v[j]], values[winner]
    return sel


def _bounds(a, at, k, prefix, top_rows, exact, max_abs):
    greedy = prefix[:k].copy()
    row = top_rows[:, k - 1].argmin()
    weights, alternate = _dual(a, at, k, greedy, row)
    column = _dot(weights, a)
    upper = float(np.sort(column)[-k:].sum())
    if not exact:
        # Outward rounding for non-integral floating-point data. With a
        # simplex witness, each column dot has sum of magnitudes <= max_abs.
        slack = np.finfo(float).eps * (4 * a.shape[0] + 4 * k + 16) * k * max(1.0, max_abs)
        upper = float(np.nextafter(upper + slack, np.inf))

    sel = greedy
    lower = float(at[sel].sum(axis=0).min())
    if k == 1:
        starts = [np.array([a.min(axis=0).argmax()], dtype=np.int64)]
    else:
        starts = [greedy, alternate]
    cap = np.floor(upper) if exact else upper
    for candidate in starts:
        if cap <= lower:
            break
        if 1 < k < a.shape[1]:
            candidate = _improve(a, at, candidate)
        # Always evaluate a fresh sum on the actual original entries.
        value = float(at[candidate].sum(axis=0).min())
        if value > lower:
            lower, sel = value, candidate.copy()
    if 2 <= k <= a.shape[1] - 2 and lower < cap:
        paired = _pairs(a, at, sel)
        if not np.array_equal(paired, sel):
            paired = _improve(a, at, paired)
            value = float(at[paired].sum(axis=0).min())
            if value > lower:
                lower, sel = value, paired.copy()
    if len(np.unique(sel)) != k or lower > upper:
        raise ArithmeticError("Invalid max-min certificate")
    return dict(sel=np.asarray(sel, dtype=np.int64), lower=lower, upper=upper, weights=weights)


def solve(a, ks):
    """Return {k: dict(sel, lower, upper, weights)} for each requested k.

    Matrices must be nonempty, real and finite. Budgets are integers in
    [1,n]. Calls are deterministic. Different budgets need not be nested.
    """
    a = np.asarray(a)
    if a.ndim != 2 or not a.size or a.dtype.kind not in "iuf":
        raise ValueError("Expected a real, nonempty [constraints, clips] matrix")
    limits = tuple(ks)
    if not limits or any(
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or not 1 <= k <= a.shape[1]
        for k in limits
    ):
        raise ValueError("ks must contain integers in [1,n]")
    limits = sorted(set(map(int, limits)))
    largest = limits[-1]
    a = a.astype(np.float64, order="K", copy=False)
    max_abs = max(abs(float(a.min())), abs(float(a.max())))
    if not np.isfinite(max_abs) or largest * max_abs > (1 << 50):
        raise ValueError("Nonfinite data or excessive numerical range")
    exact = largest * max_abs * _Q <= (1 << 53) and np.all(a == np.rint(a))
    prefix = _prefix(a, largest)
    a = np.ascontiguousarray(a)
    top = np.partition(a, a.shape[1] - largest, axis=1)[:, -largest:].copy()
    top.sort(axis=1)
    top_rows = np.cumsum(top[:, ::-1], axis=1)
    at = np.ascontiguousarray(a.T)
    return {k: _bounds(a, at, k, prefix, top_rows, exact, max_abs) for k in limits}
