"""Standalone synthetic checks. Run with one BLAS thread as in contrast.md."""
import json
from time import perf_counter

import numpy as np

from contrast import ARMS, contrast
from score_revision import score


def example(m):
    rng = np.random.default_rng(42)
    y = np.repeat(np.arange(10), m)
    n = len(y)
    codes, winners = {}, {}
    for arm, offset in zip(ARMS, (0, 10)):
        ids = np.tile(np.arange(64, dtype=np.int32), (2*n, 1))
        values = np.zeros_like(ids, dtype=np.float32)
        values[np.arange(n), np.where(y == 0, 0, y + offset)] = 1
        x = values[n:]
        x[:, :20] = rng.integers(0, 5, (n, 20))
        x[:, 0] = 0                         # silent in both arms
        x[:, 1] = 0
        x[-1, 1] = 1                        # one firing
        x[:, 2] = 1                         # dense constant
        x[:, 3] = y == 3                    # exactly m
        x[:, 4] = np.arange(n) < m - 1 + (offset > 0) * 2
        winners[arm], _ = score(ids, values, np.tile(y, 2), width=64)
        codes[arm] = ids[n:], x
    units = sorted({r["feature"] for rows in winners.values()
                    for r in rows if r["metric"] != "sparse"})
    raw = rng.integers(-3, 4, (n, len(units))).astype(np.float32)
    raw[:, units.index(1)] = -2             # fractional top one, then zero fill
    return raw, codes, winners, y, units


def top(x, k):
    """Slow oracle assigns each sorted tie group its share of the budget."""
    order = np.argsort(-x)
    w = np.zeros(len(x))
    for group in np.split(order, np.flatnonzero(np.diff(x[order])) + 1):
        w[group] = min(k, len(group)) / len(group)
        k -= min(k, len(group))
    return w


def check():
    raw, codes, winners, y, units = example(7)
    # A sparse-only ID must have no effect on raw column indexing.
    winners["checkpoint"][-1]["feature"] = 63
    summaries, details = contrast(raw, codes, winners, y)
    assert (len(summaries), len(details)) == (20, 80)
    json.dumps([summaries, details], allow_nan=False)
    assert sum(s["replaced"] for s in summaries) == 18
    for i, s in enumerate(summaries):
        block = details[4*i:4*i+4]
        truth = {}
        for d in block:
            arm, f = d["arm"], d["feature"]
            x = codes[arm][1][:, f]  # fixture stores IDs in order
            z = raw[:, units.index(f)]
            mask = y == d["target"]
            m, r = int(mask.sum()), int((x > 0).sum())
            if d["metric"] == "j":
                p, q = (x > 0).astype(float), top(z, r)
            else:
                p, q = top(x, m), top(z, min(r, m))
                if r < m:
                    q += (1 - q) * (m-r) / (len(y)-r)
            def j(w):
                return w[mask].mean() - w[~mask].mean()
            truth[arm, d["origin"]] = np.array([j(p), j(q)])
            tv = np.abs(p-q).sum()/2
            np.testing.assert_allclose([d["actual"], d["reference"], d["tv"]],
                                       [j(p), j(q), tv], atol=1e-13)
            assert abs(j(p)-j(q)) <= tv*(1/m + 1/(len(y)-m)) + 1e-13
            assert tv <= min(p.sum(), len(y)-p.sum()) + 1e-12
            if f == 1:
                assert d["raw_tie_weight"] == 1/len(y)
                if d["metric"] == "fixed":
                    assert d["tie_weight"] == d["raw_fill_weight"] == (m-1)/(len(y)-1)
        a, b = ARMS
        within, rate = sum(truth[b, o] - truth[a, o] for o in ARMS)/2
        delta = truth[b, b][0] - truth[a, a][0]
        np.testing.assert_allclose([s[k] for k in ("delta", "replacement", "rate", "residual")],
                                   [delta, delta-within, rate, within-rate], atol=1e-13)
        assert abs(s["residual"]) <= s["residual_bound"] + 1e-12
        if s["metric"] == "fixed" and all(d["positives"] >= m for d in block):
            assert s["rate"] == 0
    assert any(s["cancellation"] > 1e-6 for s in summaries)
    winners["discovery"][0]["test"] += 0.01
    try:
        contrast(raw, codes, winners, y)
    except ValueError as exc:
        assert "score mismatch" in str(exc)
    else:
        raise AssertionError("Corrupt winner score accepted")


if __name__ == "__main__":
    check()
    args = example(500)[:4]
    start = perf_counter()
    for _ in range(10):
        contrast(*args)
    print(f"Passed. Synthetic n=5000 mean {(perf_counter()-start)/10:.4f} s per draw")
