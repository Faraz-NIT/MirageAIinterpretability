"""Small dense reference with exact arithmetic, independent of scorer internals."""
from fractions import Fraction
import json
import numpy as np


def reference(x, y, target, f):
    a = x[:, f].tolist()
    truth = (y == target).tolist()
    m = sum(truth)
    other = len(a) - m
    cutoff = sorted(a, reverse=True)[m - 1]
    ties = a.count(cutoff)
    slots = m - sum(v > cutoff for v in a)
    weights = [Fraction(slots, ties) if v == cutoff else int(v > cutoff) for v in a]
    tp = sum(v > 0 and match for v, match in zip(a, truth))
    fp = sum(v > 0 and not match for v, match in zip(a, truth))
    ft = sum(w for w, match in zip(weights, truth) if match)
    ff = sum(w for w, match in zip(weights, truth) if not match)
    return dict(positives=tp + fp, tp=tp, fp=fp, fractional_tp=ft,
                j=Fraction(tp, m) - Fraction(fp, other),
                fixed=Fraction(ft, m) - Fraction(ff, other),
                cutoff=cutoff, ties=ties, tie_slots=slots)


def check(scorer, ids, vals, y, width):
    rows, diag = scorer(ids, vals, y, width)
    json.dumps([rows, diag], allow_nan=False)
    x = np.zeros((len(y), width))
    x[np.arange(len(y))[:, None], ids] = vals
    n = len(y) // 2
    counts = sorted((x[:n] > 0).sum(axis=0).tolist(), reverse=True)
    total = sum(counts)
    assert diag == dict(total_firings=total, active_features=sum(v > 0 for v in counts),
                        effective_features=total**2 / sum(v*v for v in counts) if total else 0.,
                        top_half_count=next(i for i in range(width+1) if 2*sum(counts[:i]) >= total),
                        top_share=counts[0]/total if total else 0.)
    lookup = {(r['target'], r['metric']): r for r in rows}
    assert len(lookup) == len(rows) == 3 * len(set(y))
    for target in set(y):
        m = int(sum(y[:n] == target))
        d = [reference(x[:n], y[:n], target, f) for f in range(width)]
        for metric in ('j', 'fixed', 'sparse'):
            field = 'fixed' if metric == 'fixed' else 'j'
            pool = [i for i in range(width) if metric != 'sparse' or d[i]['positives'] <= m]
            f = max(pool, key=lambda i: d[i][field])
            r = lookup[target, metric]
            assert r['feature'] == f, (r, f)
            test = reference(x[n:], y[n:], target, f)
            for name, result in [('discovery', d[f]), ('test', test)]:
                assert r[name] == float(result[field])
                for k, v in result.items():
                    assert r[name + '_' + k] == float(v), (r, k, v)
            hard = 0 if metric == 'sparse' and test['positives'] > m else test[field]
            assert r['hard'] == float(hard)


def smoke(scorer):
    rng = np.random.default_rng(42)
    y = np.array([0, 0, 1, 1] * 2)
    ids = np.tile(np.arange(5, dtype=np.int32), (8, 1))
    vals = np.zeros_like(ids, dtype=np.float32)
    check(scorer, ids, vals, y, 5)
    vals[:, 0] = 1
    vals[:, 1] = [1, 1, 0, 0, 3, 2, 2, 0]
    vals[:, 2] = vals[:, 1]
    vals[:, 3] = [0, 0, 1, 0, 0, 0, 1, 1]
    check(scorer, ids, vals, y, 5)
    for c, m in [(2, 1), (3, 4), (5, 3), (10, 2)]:
        for i in range(12):
            n = c*m
            y = np.concatenate([rng.permutation(np.repeat(np.arange(c)*3+2, m)) for _ in range(2)])
            ids = np.array([rng.choice(9, 5, replace=False) for _ in range(2*n)], dtype=np.int32)
            vals = rng.integers(0, 4, ids.shape).astype(np.float32)
            if i % 2:
                vals *= rng.random(ids.shape, dtype=np.float32)
            check(scorer, ids, vals, y, 10)
    print('Synthetic smoke tests passed')


def test_score():
    from score_revision import score
    smoke(score)


if __name__ == '__main__':
    test_score()
