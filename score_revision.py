"""Deterministic CPU scorer. Run this file directly for synthetic smoke tests."""
import numpy as np


def _split(ids, vals, labels, width, c, m):
    n = len(labels)
    image, slot = np.nonzero(vals > 0)
    unit = ids[image, slot].astype(np.int64)
    key = unit * c + labels[image]
    pos = np.bincount(unit, minlength=width)

    def counts(keys):
        return np.bincount(keys, minlength=width * c).reshape(width, c)

    hits = counts(key)
    binary = c * hits - pos[:, None]

    # Fixed TP = above-target hits + budget * tied-target hits / tie size.
    # Below capacity all positives are above the zero cutoff.
    ties = n - pos
    budget = m - pos
    numerator = hits * (n - m) + budget[:, None] * m
    cutoff = np.zeros(width, dtype=vals.dtype)

    # At exactly m, even the weakest positive tie is taken in full.
    exact = np.flatnonzero(pos == m)
    if exact.size:
        keep = pos[unit] == m
        u = unit[keep]
        a = vals[image[keep], slot[keep]]
        cutoff[exact] = np.inf
        np.minimum.at(cutoff, u, a)
        ties[exact] = np.bincount(u[a == cutoff[u]], minlength=width)[exact]
        budget[exact] = ties[exact]
        numerator[exact] = hits[exact] * ties[exact, None]

    dense = np.flatnonzero(pos > m)
    if dense.size:
        keep = pos[unit] > m
        u = unit[keep]
        a = vals[image[keep], slot[keep]]
        order = np.lexsort((-a, u))
        ends = np.cumsum(pos[dense])
        cutoff[dense] = a[order[ends - pos[dense] + m - 1]]
        # Class labels enter only after the cutoff is fixed.
        threshold = cutoff[u]
        above = a > threshold
        equal = a == threshold
        local_key = np.searchsorted(dense, u) * c + labels[image[keep]]

        def local_counts(mask):
            return np.bincount(local_key[mask], minlength=dense.size * c).reshape(-1, c)

        high = local_counts(above)
        tied = local_counts(equal)
        ties[dense] = tied.sum(axis=1)
        budget[dense] = m - high.sum(axis=1)
        numerator[dense] = high * ties[dense, None] + tied * budget[dense, None]

    return pos, hits, binary, numerator, ties, budget, cutoff


def _diagnostics(pos):
    total = int(pos.sum())
    ordered = np.sort(pos)[::-1]
    half = int(np.searchsorted(np.cumsum(ordered), (total + 1) // 2)) + 1 if total else 0
    return dict(total_firings=total, active_features=int(np.count_nonzero(pos)),
                effective_features=total**2 / int(pos @ pos) if total else 0.0,
                top_half_count=half, top_share=int(ordered[0]) / total if total else 0.0)


def score(ids, vals, y, width=49152):
    """Score paired balanced splits. Input rows must have distinct valid IDs."""
    ids, vals, y = map(np.asarray, (ids, vals, y))
    if (ids.ndim != 2 or ids.shape != vals.shape or y.shape != (len(ids),)
            or not len(ids) or len(ids) % 2 or width < 1):
        raise ValueError("Expected aligned arrays with two nonempty equal splits")
    if (ids.dtype.kind not in 'iu' or y.dtype.kind not in 'iu'
            or (ids.size and (ids.min() < 0 or ids.max() >= width))
            or not np.isfinite(vals).all() or np.any(vals < 0)):
        raise ValueError("Expected valid integer IDs and labels and finite nonnegative activations")
    n = len(y) // 2
    targets, labels = np.unique(y, return_inverse=True)
    labels = labels.ravel()
    c = len(targets)
    m = n // c
    if c < 2 or any(np.any(np.bincount(z, minlength=c) != m)
                    for z in (labels[:n], labels[n:])):
        raise ValueError("Both splits must contain the same balanced classes")
    discovery, test = [_split(ids[s], vals[s], labels[s], width, c, m)
                       for s in (slice(None, n), slice(n, None))]
    pos, _, binary, numerator, ties, _, _ = discovery
    eligible = np.flatnonzero(pos <= m)
    if not eligible.size:
        raise ValueError("No eligible sparse feature on discovery")
    # TP fractions have denominators <= n and values <= m. At contract
    # sizes their minimum distinct gap 1/n^2 exceeds float64 spacing.
    # Divide once from exact integers so equivalent fractions round alike.
    winners = [('j', binary.argmax(axis=0)),
               ('fixed', (numerator / ties[:, None]).argmax(axis=0)),
               ('sparse', eligible[binary[eligible].argmax(axis=0)])]
    rows = []
    for metric, selected in winners:
        for t, f in enumerate(selected):
            row = dict(metric=metric, target=int(targets[t]), feature=int(f))
            for name, split in (('discovery', discovery), ('test', test)):
                p, h, b, num, size, take, cut = split
                j = int(b[f, t]) / (n - m)
                fixed = int(c * num[f, t] - m * size[f]) / int((n - m) * size[f])
                row[name] = fixed if metric == 'fixed' else j
                details = dict(positives=int(p[f]), tp=int(h[f, t]), fp=int(p[f] - h[f, t]),
                               fractional_tp=int(num[f, t]) / int(size[f]),
                               j=j, fixed=fixed, cutoff=float(cut[f]),
                               ties=int(size[f]), tie_slots=int(take[f]))
                row.update({name + '_' + k: v for k, v in details.items()})
            row['hard'] = 0.0 if metric == 'sparse' and row['test_positives'] > m else row['test']
            rows.append(row)
    return rows, _diagnostics(pos)


if __name__ == '__main__':
    from test_score_revision import smoke
    smoke(score)
