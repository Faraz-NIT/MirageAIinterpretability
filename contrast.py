"""Held-out winner, rate and residual contrasts. See contrast.md for fields."""
import numpy as np

ARMS = ("discovery", "checkpoint")
METRICS = ("j", "fixed")


def _extract(code, units, n):
    ids, values = map(np.asarray, code)
    if (ids.shape != (n, 64) or ids.shape != values.shape
            or ids.dtype.kind not in "iu" or ids.min() < 0
            or values.dtype.kind != "f" or not np.isfinite(values).all()
            or values.min() < 0):
        raise ValueError("Invalid held-out sparse code")
    # Map only selected IDs. Sorting IDs is unnecessary for the contract bank.
    width = max(int(ids.max()), int(units[-1])) + 1
    if width <= 65536:
        lookup = np.full(width, -1, dtype=np.int16)
        lookup[units] = np.arange(len(units))
        col = lookup[ids]
        image, slot = np.nonzero(col >= 0)
    else:
        col = np.searchsorted(units, ids).clip(max=len(units) - 1)
        image, slot = np.nonzero(units[col] == ids)
    out = np.zeros((len(units), n), dtype=values.dtype)
    out[col[image, slot], image] = values[image, slot]
    return out


def _assignment(x, target, k, total, binary=False):
    """Average over cutoff ties, then fill a fraction of remaining mass."""
    n = len(x)
    if binary:
        cutoff = 0.0
    elif k:
        cutoff = float(np.partition(x, n - k)[n - k])
    else:
        cutoff = None
    if cutoff is None:
        above = tied = np.zeros(n, dtype=bool)
    else:
        above, tied = x > cutoff, x == cutoff
    high, size = int(above.sum()), int(tied.sum())
    slots = k - high
    tie_weight = slots / size if size else 0.0
    fill = (total - k) / (n - k) if k < n else 0.0
    weights = above.astype(float)
    weights[tied] = tie_weight
    if fill:
        weights += fill * (1 - weights)
    high_tp = int(np.count_nonzero(above & target))
    tied_tp = int(np.count_nonzero(tied & target))
    tp = high_tp + tie_weight * tied_tp
    m = int(target.sum())
    tp += fill * (m - tp)
    score = ((n // m) * tp - total) / (n - m)
    audit = dict(cutoff=cutoff, above=high, above_tp=high_tp, ties=size,
                 tied_tp=tied_tp, tie_slots=slots, tie_weight=tie_weight,
                 fill_weight=fill, tp=tp, fp=total - tp)
    return weights, score, audit


def _measure(x, projection, target, metric):
    n, m = len(x), int(target.sum())
    positive = x > 0
    r = int(positive.sum())
    binary = metric == "j"
    total = r if binary else m
    k = min(r, total)
    actual, s, audit = _assignment(x, target, total, total, binary)
    reference, ref, raw_audit = _assignment(projection, target, k, total)
    tv = float(np.abs(actual - reference).sum()) / 2
    bound = tv * (1 / m + 1 / (n - m))
    if abs(s - ref) > bound + 1e-12:
        raise ArithmeticError("Equal-mass TV bound violated")
    return dict(n=n, m=m, positives=r, positive_tp=int((positive & target).sum()),
                budget=total, raw_k=k, actual=s, reference=ref, gap=s-ref,
                tv=tv, bound=bound, **audit,
                **{"raw_" + key: v for key, v in raw_audit.items()})


def contrast(raw, codes, winners, y):
    """Return summaries and four audit rows per metric and target, in A/B order."""
    y, raw = np.asarray(y), np.asarray(raw)
    labels, counts = np.unique(y, return_counts=True)
    if (y.ndim != 1 or y.dtype.kind not in "iu" or len(labels) < 2
            or np.any(counts != counts[0])):
        raise ValueError("Expected balanced held-out integer labels")
    keys = [(metric, int(t)) for metric in METRICS for t in labels]
    selected = {}
    for arm in ARMS:
        rows = [r for r in winners[arm] if r["metric"] in METRICS]
        selected[arm] = {(r["metric"], int(r["target"])): r for r in rows}
        if len(rows) != len(keys) or set(selected[arm]) != set(keys):
            raise ValueError("Expected one winner per metric and target per arm")
    units = np.array(sorted({int(row["feature"]) for bank in selected.values()
                             for row in bank.values()}))
    if (units[0] < 0 or raw.shape != (len(y), len(units))
            or raw.dtype.kind != "f" or not np.isfinite(raw).all()):
        raise ValueError("Expected finite held-out projections for the winner union")
    columns = {int(f): i for i, f in enumerate(units)}
    banks = {arm: _extract(codes[arm], units, len(y)) for arm in ARMS}
    summaries, details = [], []
    for metric, target in keys:
        mask = y == target
        pair = [selected[arm][metric, target] for arm in ARMS]
        a, b = [int(row["feature"]) for row in pair]
        base = dict(metric=metric, target=target, a=a, b=b)
        cells = []
        for arm in ARMS:
            for origin, feature, row in zip(ARMS, (a, b), pair):
                i = columns[feature]
                d = _measure(banks[arm][i], raw[:, i], mask, metric)
                if arm == origin and not abs(d["actual"] - float(row["test"])) <= 1e-12:
                    raise ValueError(f"Winner test score mismatch for {arm} {metric} {target}")
                details.append(dict(**base, arm=arm, origin=origin, feature=feature, **d))
                cells.append(d)
        aa, ab, ba, bb = [d["actual"] for d in cells]
        replacement = ((ab - aa) + (bb - ba)) / 2

        def change(field):
            return sum(cells[i+2][field] - cells[i][field] for i in (0, 1)) / 2

        rate, residual = change("reference"), change("gap")
        delta = bb - aa
        parts = (replacement, rate, residual)
        if abs(sum(parts) - delta) > 1e-12:
            raise ArithmeticError("Contrast failed to close")
        summaries.append(dict(**base, replaced=int(a != b), score_a=aa, score_b=bb,
                              delta=delta, replacement=replacement, rate=rate,
                              residual=residual, residual_bound=sum(d["bound"] for d in cells)/2,
                              cancellation=max(0., (sum(map(abs, parts)) - abs(delta))/2)))
    return summaries, details
