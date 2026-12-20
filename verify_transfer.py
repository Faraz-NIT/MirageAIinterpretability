"""Audit the midpoint experiment offline without importing the production scorer."""
import os
for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

PANELS = ("cifar10", "eurosat", "stl10")
EPS = 1e-12


def check(ok, *message):
    if not ok:
        raise ValueError(" ".join(map(str, message)))


def counts(ids, values, y, width=49152):
    """Integer fractions of hits from sorted columns, with implicit zeros."""
    n = len(y)
    m = n // 10
    check(n % 10 == 0 and n <= 5000 and
          np.all(np.bincount(y, minlength=10) == m), "unbalanced targets")
    i, j = np.nonzero(values > 0)
    units = ids[i, j]
    order = np.argsort(units, kind="stable")
    units, labels, vals = units[order], y[i[order]], values[i[order], j[order]]
    cumulative = np.searchsorted(units, np.arange(width + 1))
    # For r < m, fractional hits = [hits*(n-m) + m*(m-r)] / (n-r).
    r = np.diff(cumulative)
    pos = np.bincount(units.astype("int64") * 10 + labels, minlength=width*10).reshape(width, 10)
    num, den = pos*(n-m) + m*(m-r[:, None]), n-r
    for u in np.flatnonzero(r >= m):
        sl = slice(cumulative[u], cumulative[u+1])
        permutation = vals[sl].argsort()[::-1]
        sorted_values = vals[sl][permutation]
        classes = labels[sl][permutation]
        cutoff = sorted_values[m-1]
        hi = np.count_nonzero(sorted_values > cutoff)
        stop = np.count_nonzero(sorted_values >= cutoff)
        den[u] = stop-hi
        num[u] = ((stop-hi)*np.bincount(classes[:hi], minlength=10)
                  + (m-hi)*np.bincount(classes[hi:stop], minlength=10))
    return num, den[:, None]


def best(num, den):
    """Exact tournament. For means, cross-products are at most 1.25e18."""
    # At most 5000 images, m <= 500 and den <= 2*5000**2.
    check(np.all((den > 0) & (den <= 50_000_000))
          and np.all((num >= 0) & (num <= den*500)), "unsafe ratio range")
    winner = np.broadcast_to(np.arange(len(num))[:, None], num.shape)
    den = np.broadcast_to(den, num.shape)
    while len(winner) > 1:
        left = np.arange(0, len(winner), 2)
        right = np.minimum(left+1, len(winner)-1)
        ix = np.where(num[left]*den[right] < num[right]*den[left],
                      right[:, None], left[:, None])
        winner, num, den = (np.take_along_axis(x, ix, axis=0) for x in (winner, num, den))
    return winner[0]


def choices(a, b):
    na, da = a
    nb, db = b
    summed = na*db + nb*da
    smaller = np.minimum(na*db, nb*da)
    return [best(na, da), best(nb, db), best(summed, 2*da*db), best(smaller, da*db)]


def score(pair, unit, target, m=500):
    num, den = pair
    return (10*int(num[unit, target]) - m*int(den[unit, 0])) / (9*m*int(den[unit, 0]))


ARMS = ("discovery", "checkpoint")
RULES = ("A", "B", "mean", "min")
FIELDS = ("discovery_a", "discovery_b", "test_a", "test_b", "test_c")


def sample(root, token, draw):
    """Use main A/B sparse archives and follow-up C archive, independent of scores."""
    pairs = []
    for arm in (*ARMS, "midpoint"):
        source = "move" if arm == "midpoint" else "rev"
        path = root / (source + token) / f"sample_{draw}_{arm}.npz"
        with np.load(path, allow_pickle=False) as data:
            ids, v, y = data["ids"], data["values"], data["y"]
        check(ids.shape == v.shape == (10000, 64) and ids.dtype.kind in "iu"
              and ids.min() >= 0 and ids.max() < 49152, "invalid IDs", path)
        check(np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0),
              "repeated feature ID", path)
        check(np.all(np.isfinite(v)) and np.all(v >= 0)
              and np.all(np.diff(v, axis=1) <= 0), "invalid activations", path)
        check(np.array_equal(y, np.tile(np.repeat(np.arange(10), 500), 2)),
              "wrong split", path)
        pairs.append(tuple(counts(ids[s], v[s], y[s]) for s in (slice(5000), slice(5000, None))))
    vectors = [pairs[0][0], pairs[1][0], *(p[1] for p in pairs)]
    winners = choices(*vectors[:2])
    return {(t, rule): (int(f[t]), tuple(score(p, f[t], t) for p in vectors))
            for rule, f in zip(RULES, winners) for t in range(10)}


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    return len(a) == len(b) and all(abs(x-y) <= EPS for x, y in zip(a, b))


def check_grid(rows):
    """Each winner must maximize its discovery objective among reported contenders."""
    for r, (f, v) in rows.items():
        a, b = v[:2]
        for g, w in rows.values():
            if f == g:
                check(close(v, w), "same unit, different scores", f, g)
            c, d = w[:2]
            if r == "mean":
                # Means can be indistinguishably close after CSV rounding.
                check(a + b + EPS >= c + d, "inferior mean among reported candidates")
                if sorted((a, b)) == sorted((c, d)):
                    check(f <= g, "wrong mean tie")
            else:
                quality = {"A": a, "B": b, "min": min(a,b)}[r]
                other = {"A": c, "B": d, "min": min(c,d)}[r]
                check((quality, -f) >= (other, -g), "inferior choice or wrong tie", r, f, g)


def audit(root, token, panel, layer):
    rev, switch, move = [root / (prefix + token) for prefix in ("rev", "switch", "move")]
    check((move / f"{panel}_split.csv").read_bytes() == (rev / f"{panel}_split.csv").read_bytes(),
          "split mismatch", token, panel)
    stem = f"{panel}_{layer}"
    prior = {(int(r["draw"]), int(r["target"]), r["arm"]): r
             for r in read(rev / (stem + "_scores.csv"))
             if r["metric"] == "fixed" and r["arm"] in ARMS}
    cross = {(int(r["draw"]), int(r["target"]), r["origin"], r["arm"]): r
             for r in read(switch / (stem + "_detail.csv")) if r["metric"] == "fixed"}
    check(len(prior) == 400 and len(cross) == 800, "missing reference cases")
    records = {}
    for r in read(move / (stem + "_transfer.csv")):
        i, t, rule, f = int(r["draw"]), int(r["target"]), r["rule"], int(r["feature"])
        check((r["token"], r["panel"], int(r["layer"])) == (token, panel, layer), "cell mismatch")
        check(i in range(-1, 19) and t in range(10) and rule in RULES, "unexpected row")
        expected_seed = int(prior[i, t, "discovery"]["seed"])
        check(int(r["seed"]) == expected_seed, "seed mismatch", i, t)
        values = tuple(float(r[k]) for k in FIELDS)
        check(0 <= f < 49152 and all(-1/9 <= x <= 1 for x in values), "range error")
        check((i,t,rule) not in records, "duplicate row")
        records[i,t,rule] = f, values
    check(len(records) == 800, "expected 800 rows", stem)
    count = 0
    for i in range(-1, 19):
        full = sample(root, token, i) if panel == "cifar10" and layer == 5 and i <= 0 else None
        for t in range(10):
            group = {rule: records[i,t,rule] for rule in RULES}
            check_grid(group)
            for k, arm in enumerate(ARMS):
                f, values = group[RULES[k]]
                orig = prior[i,t,arm]
                check(f == int(orig["feature"]) and
                      close((values[k], values[2+k]), (float(orig["discovery"]), float(orig["test"]))),
                      "main endpoint mismatch", token, stem, i, t, arm)
                for j, at in enumerate(ARMS):
                    observed = cross[i,t,arm,at]
                    check(f == int(observed["feature"]) and
                          abs(values[2+j]-float(observed["actual"])) <= EPS,
                          "crossed endpoint mismatch", token, stem, i, t, arm, at)
            if full is not None:
                for rule, (f, values) in group.items():
                    winner, scores = full[t,rule]
                    check(winner == f and close(scores, values), "sparse mismatch",
                          token, i, t, rule, f, winner, values, scores)
                    count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--only", choices=("cls", "patch"))
    args = parser.parse_args()
    for token in ([args.only] if args.only else ("cls", "patch")):
        n = sum(audit(args.results, token, p, l) for p, l in product(PANELS, (2, 5, 8, 11)))
        check(n == 80, "missing archive replay")
        print(token, "9,600 transfer rows, 2,400 paired target searches,",
              n, "full 49,152-column replays and three held-out scores per replay")
