"""Re-derive paired retrieval estimates, signs and MC errors from bank and switch CSVs."""
import csv
from collections import defaultdict
from math import fsum, sqrt
from pathlib import Path
from statistics import fmean, variance

EPS = 1e-12
DIMS = ("token", "panel", "layer")
PARTS = ("delta", "replacement", "rate", "residual", "cancellation", "replaced")


def rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def cell(row):
    return tuple(row[k] for k in DIMS)


def sources():
    banks = defaultdict(dict)
    contrasts = defaultdict(lambda: defaultdict(list))
    crossed = defaultdict(lambda: defaultdict(list))
    for path in Path("results").glob("rev*/*_banks.csv"):
        for r in rows(path):
            banks[cell(r), int(r["draw"])][r["arm"]] = r
    for path in Path("results").glob("switch*/*_contrast.csv"):
        for r in rows(path):
            by_target = contrasts[cell(r), int(r["draw"]), r["metric"]]
            for k in PARTS:
                by_target[k].append(float(r[k]))
    for path in Path("results").glob("switch*/*_detail.csv"):
        for r in rows(path):
            if r["metric"] != "fixed":
                continue
            group = crossed[cell(r), int(r["draw"])]
            key = r["origin"][0] + r["arm"][0]
            group[key].append(float(r["actual"]))
            if key in ("dc", "cd"):
                group["silent_A_at_B" if key == "dc" else "silent_B_at_A"].append(int(r["positives"]) == 0)
    if len(banks) != 480 or len(contrasts) != 960 or len(crossed) != 480:
        raise ValueError("Incomplete result grid")
    for group in crossed.values():
        for key, x, y in (("freeze_A", "dc", "dd"), ("freeze_B", "cc", "cd"),
                           ("A_reselection_gain", "dd", "cd"), ("B_reselection_gain", "cc", "dc"),
                           ("reselect", "cc", "dd")):
            group[key] = [fmean(group[x])-fmean(group[y])]
    return banks, contrasts, crossed


def verify(row, cells, value):
    sampled = row["bank"] == "rotated"
    observed = [c for c in cells if all(row.get(k) in (None, "", "all", v) for k, v in zip(DIMS, c))]
    draws = range(19) if sampled else (-1,)
    vectors = [[value(c, d) for d in draws] for c in observed]
    means = list(map(fmean, vectors))
    flat = [x for group in vectors for x in group]
    prefix = "positive", "negative", "zero"
    tests = lambda x: x > EPS, lambda x: x < -EPS, lambda x: abs(x) <= EPS
    expected = dict(mean=fmean(means), cells=len(means), cell_draws=len(flat))
    if sampled:
        expected["mc_se"] = sqrt(fsum(variance(v)/len(v) for v in vectors)) / len(vectors)
    elif row["mc_se"]:
        raise ValueError("Unrotated result with a Monte Carlo error")
    for title, sign in zip(prefix, tests):
        expected[title+"_cells"] = expected[title] = sum(map(sign, means))
        expected[title+"_draws"] = sum(map(sign, flat))
    expected.update(gains=expected["positive"], losses=expected["negative"])
    for key, x in expected.items():
        if key in row and not abs(float(row[key])-x) <= EPS:
            raise ValueError((key, x, row))


def diagnostics():
    # Use fractional hit counts for precision, independently of the J conversion.
    hits = defaultdict(dict)
    movement = defaultdict(list)
    for path in Path("results").glob("switch*/*_detail.csv"):
        for r in rows(path):
            if r["metric"] != "fixed":
                continue
            bank = "native" if int(r["draw"]) < 0 else "rotated"
            movement[bank].append(float(r["tv"])/int(r["m"]))
            if r["origin"] == "discovery":
                hits[bank, cell(r), r["draw"], r["target"]][r["arm"]] = (
                    100*float(r["tp"])/int(r["m"]), int(r["positives"]) == 0)
    seen = set()
    for r in rows(Path("analysis/silence.csv")):
        selected = [(v["discovery"][0], v["checkpoint"][0])
                    for (bank, *_), v in hits.items() if bank == r["bank"] and
                    v["checkpoint"][1] == int(r["silent_at_B"])]
        seen.add((r["bank"], r["silent_at_B"]))
        if len(selected) != int(r["n"]) or any(
                abs(float(r[f])-fmean(vals)) > EPS
                for f, vals in zip(("precision_A", "precision_B"), zip(*selected))):
            raise ValueError(f"Conditional precision mismatch {r}")
    for r in rows(Path("analysis/slot_movement.csv")):
        a = movement[r["bank"]]
        seen.add(r["bank"])
        if len(a) != int(r["items"]) or abs(fmean(a)-float(r["mean_fraction"])) > EPS:
            raise ValueError(f"Movement mismatch {r}")
    if len(seen) != 6:
        raise ValueError("Missing conditional precision or movement")


def midpoint(cells):
    by_draw = defaultdict(dict)
    for path in Path("results").glob("move*/*_transfer.csv"):
        for r in rows(path):
            scores = tuple(float(r[k]) for k in ("test_a", "test_b", "test_c"))
            a, b, _ = scores
            by_draw[cell(r), int(r["draw"])][r["rule"], int(r["target"])] = (
                *scores, min(a,b), (a+b)/2, int(r["feature"]))
    names = ("A", "B", "C", "lower", "average", "same_id")
    def value(c, d):
        group = by_draw[c,d]
        vals = [group[policy, t][k] for t in range(10)]
        if not ref:
            return fmean(vals)
        other = [group[ref, t][k] for t in range(10)]
        if k == 5:
            return fmean(u == v for u,v in zip(vals, other))
        return fmean(vals)-fmean(other)
    seen = set()
    for r in rows(Path("analysis/transfer.csv")):
        policy, ref, k = r["policy"], r["reference"], names.index(r["metric"])
        seen.add((r["bank"], r["panel"], policy, ref, k))
        verify(r, cells, value)
    if len(seen) != 448:
        raise ValueError(f"Unexpected transfer estimate count {len(seen)}")
    return len(seen)


def run():
    banks, contrasts, crossed = sources()
    cells = sorted({c for c, d in banks})
    count = 0
    for r in rows(Path("analysis/main.csv")):
        if r["measure"] != "test_score":
            continue
        def value(c, d):
            levels = banks[c,d]
            first = float(levels[r["arm"]][r["metric"]])
            return first - (float(levels[r["minus"]][r["metric"]]) if r["minus"] else 0)
        verify(r, cells, value)
        count += 1
    for r in rows(Path("analysis/decomposition.csv")):
        if r["measure"] not in PARTS:
            continue
        verify(r, cells, lambda c, d: fmean(contrasts[c,d,r["metric"]][r["measure"]]))
        count += 1
    for r in rows(Path("analysis/portability.csv")):
        verify(r, cells, lambda c, d: fmean(crossed[c,d][r["measure"]]))
        count += 1
    for r in rows(Path("analysis/portability_cells.csv")):
        verify(r, cells, lambda c, d: fmean(crossed[c,d][r["contrast"]]))
        count += 1
    if count != 34 * (39 + 4*len(PARTS)) + 22 + 144:
        raise ValueError(f"Unexpected number of estimates {count}")
    diagnostics()
    print("Verified", count, "retrieval, decomposition and cross-centre estimates plus six diagnostics.")
    print("Verified", midpoint(cells), "transfer estimates, signs and MC errors.")


if __name__ == "__main__":
    run()
