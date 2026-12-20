"""Exact checks using only the Python standard library."""
from fractions import Fraction as F
from itertools import product


def check(n, m):
    # First m images are targets. Two positive levels suffice for both extremes.
    bounds = {}
    for scores in product(range(3), repeat=n):
        r = sum(x > 0 for x in scores)
        t = sum(x > 0 for x in scores[:m])
        v = sorted(scores, reverse=True)[m - 1]
        share = F(m - sum(x > v for x in scores), scores.count(v))
        p = [share if x == v else int(x > v) for x in scores]
        assert sum(p) == m
        hits = sum(p[:m])
        fixed = hits / F(m) - sum(p[m:]) / F(n - m)
        assert fixed == (hits / F(m) - F(m, n)) / (1 - F(m, n))
        if r <= m:
            binary = F(t, m) - F(r - t, n - m)
            assert fixed == F(n - m, n - r) * binary
            assert fixed <= F(r * (n - m), m * (n - r))
        if r >= m:
            lo, hi = bounds.get((r, t), (m, 0))
            bounds[r, t] = min(lo, hits), max(hi, hits)
    for (r, t), limits in bounds.items():
        assert limits == (max(0, m - r + t), min(m, t))


if __name__ == "__main__":
    for size, budget in [(6, 3), (9, 3), (10, 1)]:
        check(size, budget)
    print("All finite-sample checks passed.")
