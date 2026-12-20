"""Read-only audit of run_panel outputs. No model or production scorer imports."""
import os
for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from scipy.sparse import csc_matrix

WIDTH, K = 49152, 64
PANELS = ("cifar10", "eurosat", "stl10")
LAYERS = (2, 5, 8, 11)
MODES = ("j", "fixed", "sparse")
HALVES = ("discovery", "test")
ARMS = ("discovery", "checkpoint", "random", "effective")
BANKS = {(d, a) for d in range(-1, 19) for a in (ARMS[:2] if d < 0 else ARMS)}
KEY = "token layer panel draw seed arm".split()
FIELDS = "positives tp fp fractional_tp j fixed cutoff ties tie_slots".split()
SCORES = KEY + ["metric", "target", "feature", "hard", *HALVES] + [
    h + "_" + f for h in HALVES for f in FIELDS]
STATS = KEY + list(MODES) + (
    "total_firings active_features effective_features top_half_count top_share "
    "active_min active_mean ids_hash values_hash").split()
# Frozen source metadata from the supplied newdata.py
SOURCES = {
    'cifar10': (50000,
        'https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/train-00000-of-00001.parquet',
        '8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883'),
    'cifar10_old': (10000,
        'https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet',
        '841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de'),
    'cifar100_old': (10000,
        'https://huggingface.co/datasets/uoft-cs/cifar100/resolve/aadb3af77e9048adbea6b47c21a81e47dd092ae5/cifar100/test-00000-of-00001.parquet',
        '98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68'),
    'eurosat': (16200,
        'https://huggingface.co/datasets/timm/eurosat-rgb/resolve/b4e28552cd5f3932b6abc37eb20d3e84901ad728/data/train-00000-of-00001.parquet',
        'ae8a233b3d5ffd2c8197ebe1f6841b3ff10e44c25300af9c34bb6c3bf20b40cb'),
    'stl10': (5000,
        'https://huggingface.co/datasets/tanganke/stl10/resolve/49ae7f94508f7feae62baf836db284306eab0b0f/data/train-00000-of-00001.parquet',
        'b450f19e41454731be0bcddc7093fcf9793fe9b64ea795e6ef18ca77f34c353d'),
}
CLASSES = {
    'cifar10': 'airplane automobile bird cat deer dog frog horse ship truck'.split(),
    'eurosat': 'AnnualCrop Forest HerbaceousVegetation Highway Industrial Pasture PermanentCrop Residential River SeaLake'.split(),
    'stl10': 'airplane bird car cat deer dog horse monkey ship truck'.split(),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(x, expected, field):
    require(x == expected, f"{field} got {x!r}, expected {expected!r}")


def near(x, expected, field):
    require(math.isclose(float(x), expected, rel_tol=0, abs_tol=1e-12),
            f"{field} got {x}, expected {expected}")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def sha(x):
    require(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x), "invalid SHA-256")


def unique(items):
    obj = dict(items)
    equal(len(obj), len(items), "unique JSON keys")
    return obj


def read_json(path):
    return json.loads(path.read_text(), object_pairs_hook=unique)


def records(path, fields):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        equal(sorted(reader.fieldnames or []), sorted(fields), str(path))
        for row in reader:
            require(None not in row and all(row.values()),
                    f"{path} line {reader.line_num} missing or extra field")
            yield row


def panel_data(folder, panel, m):
    audit = read_json(folder / f"{panel}_audit.json")
    n = SOURCES[panel][0]
    pins = [panel] + (["cifar10_old", "cifar100_old"] if panel == "cifar10" else [])
    expected = dict(dataset=panel, classes=CLASSES[panel], source_rows=n, seed=723813,
                    per_class_per_half=m, kept=20*m,
                    sources={k: dict(url=SOURCES[k][1], sha256=SOURCES[k][2]) for k in pins})
    for k, v in expected.items():
        equal(audit[k], v, k)
    sha(audit["rgb_sha256"])
    dup, old, eligible = (audit[k] for k in
                          ("duplicate_rows", "historical_matches", "eligible_by_class"))
    require(len(eligible) == 10 and all(type(x) is int and x >= 2*m for x in eligible),
            "invalid eligible counts")
    removed = n - sum(eligible)
    require(type(dup) is int and type(old) is int and dup != 1 and
            0 <= max(dup, old) <= removed <= dup + old and min(dup, old) >= 0
            and (panel == "cifar10" or old == 0), "invalid exclusion counts")
    ids, hashes = [], []
    for i, row in enumerate(records(folder / f"{panel}_split.csv",
                                    ["split", "row", "label", "rgb_sha256"])):
        equal(row["split"], "discovery" if i < 10*m else "test", "half")
        equal(int(row["label"]), i // m % 10, "label")
        rid = int(row["row"])
        require(0 <= rid < n, "row out of range")
        ids.append(rid)
        sha(row["rgb_sha256"])
        hashes.append(row["rgb_sha256"])
    for seq in (ids, hashes):
        equal(len(seq), 20*m, "split length")
        equal(len(set(seq)), len(seq), "unique split entries")
    equal(audit["row_id_sha256"], digest(np.array(ids, dtype="<i8")), "row digest")
    return audit, ids, hashes


def details(path, token, layer, panel):
    data = read_json(path)
    equal((data["token"], data["layer"], data["panel"]), (token, layer, panel), "cell")
    sha(data["x_hash"])
    if (token, layer, panel) != ("cls", 5, "cifar10"):
        equal(data.pop("max_affine_error"), None, "affine diagnostic")
    else:
        require("max_affine_error" in data, "missing affine diagnostic")
    for k in "delta_norm bias_sd effective_sd norm_mean norm_sd max_norm_error".split():
        require(k in data, f"missing {k}")
    for k, v in data.items():
        if k not in ("token", "layer", "panel", "x_hash"):
            require(type(v) in (float, int) and math.isfinite(v) and v >= 0, k)
    return tuple(data[k] for k in ("bias_sd", "norm_mean", "norm_sd"))


def observation(row, half, m):
    """Recover an integer tie numerator and check possible target allocations."""
    n = 10*m
    def get(k):
        return row[half + "_" + k]
    p, t, f, size, slots = (int(get(k)) for k in ("positives", "tp", "fp", "ties", "tie_slots"))
    cut = float(get("cutoff"))
    require(p == t+f and 0 <= t <= m and 0 <= f <= n-m and
            math.isfinite(cut) and cut >= 0 and 1 <= slots <= size <= n, half + " counts")
    frac = float(get("fractional_tp"))
    num = round(frac * size)
    near(frac, num / size, "fractional TP")
    high = m-slots
    if p < m:
        equal((cut, size, slots, num), (0, n-p, m-p, t*size + (m-t)*slots), "zero tie")
    else:
        require(cut > 0 and high+size <= p, "positive cutoff")
        # A target above the cutoff contributes size, a tied target contributes slots.
        # Solve size*A + slots*B = num, with t-A-B targets below.
        low = p-high-size
        g = math.gcd(size, slots)
        require(num % g == 0, "tie divisibility")
        step = slots // g
        first = (num//g * pow(size//g, -1, step)) % step
        require(any(0 <= num-size*a <= size*slots and
                    0 <= t-a-(num-size*a)//slots <= low
                    for a in range(first, min(t, high)+1, step)), "infeasible tie allocation")
    j = t/m - f/(n-m)
    fixed = (num/size)/m - (m-num/size)/(n-m)
    near(get("j"), j, half+" J")
    near(get("fixed"), fixed, half+" fixed")
    return p, t, cut, size, slots, num, j, fixed


def verify_rows(rows, stats, m):
    summaries = {metric: [] for metric in MODES}
    features, seen = {}, {}
    for (mode, target), row in rows.items():
        unit = int(row["feature"])
        require(0 <= unit < WIDTH, "feature range")
        obs = []
        for half in HALVES:
            item = observation(row, half, m)
            p, _, cut, size, slots, _, j, fixed = item
            signature = p, cut, size, slots
            equal(features.setdefault((unit, half), signature), signature, "feature consistency")
            equal(seen.setdefault((unit, target, half), item), item, "repeated observation")
            near(row[half], fixed if mode == "fixed" else j, half)
            obs.append(item)
        hard = fixed if mode == "fixed" else (0 if mode == "sparse" and p > m else j)
        near(row["hard"], hard, "hard")
        summaries[mode].append(hard)
    for (unit, half), (p, _, size, _) in features.items():
        known = [seen[unit, t, half] for t in range(10) if (unit, t, half) in seen]
        unknown = (10-len(known))*m
        require(0 <= p-sum(item[1] for item in known) <= unknown and
                0 <= m*size-sum(item[5] for item in known) <= unknown*size,
                "inconsistent class totals")
    for mode in MODES:
        near(stats[mode], math.fsum(summaries[mode])/10, mode+" mean")
        for target in range(10):
            candidates = []
            for other in MODES:
                u = int(rows[other, target]["feature"])
                p, tp, _, size, _, num, j, fixed = seen[u, target, "discovery"]
                if mode != "sparse" or p <= m:
                    # Rank binary scores by integers to avoid cancellation.
                    rank = (10*num-m*size)/size if mode == "fixed" else 10*tp-p
                    candidates.append((rank, -u))
            require(candidates, "no eligible winner")
            if int(stats["active_features"]) < WIDTH:
                require(max(candidates)[0] >= 0, "winner below inactive baseline")
            equal(-max(candidates)[1], int(rows[mode, target]["feature"]), "observed winner")
    total, active, half, minimum = (int(stats[k]) for k in
                                    ("total_firings", "active_features", "top_half_count", "active_min"))
    mean, eff, share = (float(stats[k]) for k in ("active_mean", "effective_features", "top_share"))
    n = 10*m
    test = round(mean*2*n)-total
    near(mean, (total+test)/(2*n), "active mean")
    require(0 <= minimum <= K and all(n*minimum <= v <= n*K for v in (total, test))
            and min(total, test) <= (n-1)*K+minimum, "firing totals")
    peak = round(share*total)
    if total:
        near(share, peak/total, "peak share")
        require(1 <= active <= min(total, WIDTH) and 1 <= peak <= n and
                peak+active-1 <= total <= peak*active and
                1 <= half <= (active+1)//2 and 2*half*peak >= total and
                (half == 1) == (2*peak >= total) and
                1 <= eff <= active and eff*peak >= total-1e-7, "concentration bounds")
        squares = round(total**2/eff)
        equal(eff, total**2/squares, "effective count")
        require((squares-total)%2 == 0 and squares >= peak**2+active-1, "sum of squares")
    else:
        equal((active, half, share, eff), (0, 0, 0, 0), "silent bank")
    for h, amount in zip(HALVES, (total, test)):
        ps = [v[0] for (_, split), v in features.items() if split == h]
        require(sum(ps) <= amount, "selected firing totals")
        if h == "discovery":
            require(max(ps) <= peak and sum(p > 0 for p in ps) <= active, "selected frequencies")


def reconstruct(ids, values, y, width=WIDTH):
    """Use CSC column slices, implicit zeros and exact integer comparisons."""
    n = len(y)//2
    m = n//10
    activity = np.count_nonzero(values, axis=1)
    diag = dict(active_min=int(activity.min()), active_mean=float(activity.mean()))
    selected = {}
    output = {}
    for h, start in zip(HALVES, (0, n)):
        sl = slice(start, start+n)
        labels = y[sl]
        image, slot = np.nonzero(values[sl])
        mat = csc_matrix((values[sl][image, slot], (image, ids[sl][image, slot])),
                         shape=(n, width))
        pos = np.diff(mat.indptr).astype(np.int64)
        hit = (mat.astype(bool).astype(np.int64).T @
               np.eye(10, dtype=np.int64)[labels])
        size = n-pos
        slots = m-pos
        cut = np.zeros(width)
        # Default boundary is zero. Replace it for every column reaching capacity.
        numerator = hit*size[:, None] + (m-hit)*slots[:, None]
        for u in np.flatnonzero(pos >= m):
            col = slice(mat.indptr[u], mat.indptr[u+1])
            v = mat.data[col]
            boundary = np.partition(v, len(v)-m)[-m]
            cut[u] = boundary
            above, tied = v > boundary, v == boundary
            size[u] = tied.sum()
            slots[u] = m-above.sum()
            weights = above*size[u] + tied*slots[u]
            numerator[u] = 0
            np.add.at(numerator[u], labels[mat.indices[col]], weights)
        if h == "discovery":
            descending = np.sort(pos)[::-1]
            total = int(pos.sum())
            diag.update(total_firings=total, active_features=int(np.count_nonzero(pos)),
                        effective_features=total**2/int(np.square(pos).sum()) if total else 0.,
                        top_half_count=int(np.count_nonzero(2*descending.cumsum() < total))+1 if total else 0,
                        top_share=int(descending[0])/total if total else 0.)
            binary = 9*hit-(pos[:, None]-hit)
            for target in range(10):
                for mode in MODES:
                    if mode == "fixed":
                        # Pairwise tournament. Keep the left index on equality.
                        idx = np.arange(width)
                        while len(idx) > 1:
                            left, right = idx[::2].copy(), idx[1::2]
                            a = left[:len(right)]
                            better = numerator[right, target]*size[a] > numerator[a, target]*size[right]
                            a[better] = right[better]
                            idx = left
                        winner = idx[0]
                    else:
                        ranks = binary[:, target]
                        if mode == "sparse":
                            ranks = np.where(pos <= m, ranks, -n-1)
                        winner = np.argmax(ranks)
                    selected[mode, target] = int(winner)
        for key, u in selected.items():
            target = key[1]
            output[key, h] = (pos[u], hit[u, target], cut[u], size[u], slots[u],
                              numerator[u, target])
    return selected, output, diag


def sample(path, rows, stats, m):
    with np.load(path, allow_pickle=False) as archive:
        equal(sorted(archive.files), ["ids", "values", "y"], "archive keys")
        ids, values, y = (archive[k] for k in ("ids", "values", "y"))
    for data, shape, dtype in ((ids, (20*m, K), "uint16"), (values, (20*m, K), "float32"),
                               (y, (20*m,), "int64")):
        equal(data.shape, shape, "sample shape")
        equal(data.dtype, np.dtype(dtype), "sample dtype")
    require(np.array_equal(y, np.tile(np.repeat(np.arange(10), m), 2)), "sample labels")
    require(ids.max() < WIDTH and np.all(np.diff(np.sort(ids, axis=1), axis=1) != 0),
            "invalid or repeated IDs")
    require(np.isfinite(values).all() and values.min() >= 0 and
            np.all(values[:, 1:] <= values[:, :-1]), "invalid activations")
    equal(digest(ids.astype(np.int32)), stats["ids_hash"], "ID digest")
    equal(digest(values), stats["values_hash"], "values digest")
    winners, observations, diag = reconstruct(ids, values, y)
    for k, v in diag.items():
        equal(float(stats[k]), v, k)
    for key, u in winners.items():
        equal(int(rows[key]["feature"]), u, f"{key} winner")
        for h in HALVES:
            equal(observation(rows[key], h, m)[:6], observations[key, h], f"{key} {h}")


def cell(folder, token, panel, layer, m):
    name = f"{panel}_{layer}"
    constants = details(folder / (name+"_details.json"), token, layer, panel)
    stats, scores = {}, {key: {} for key in BANKS}
    for suffix, fields in (("banks", STATS), ("scores", SCORES)):
        for row in records(folder / f"{name}_{suffix}.csv", fields):
            d = int(row["draw"])
            key = d, row["arm"]
            require(key in BANKS, f"unexpected bank {key}")
            seed = -1 if d < 0 else (20480300 + 100000*(token == "patch") +
                                     1000*layer + 100*PANELS.index(panel) + d)
            equal((row["token"], row["panel"], int(row["layer"]), int(row["seed"])),
                  (token, panel, layer, seed), f"{key} pairing")
            if suffix == "banks":
                require(key not in stats, f"duplicate bank {key}")
                for field in ("ids_hash", "values_hash"):
                    sha(row[field])
                stats[key] = row
            else:
                obs = row["metric"], int(row["target"])
                require(obs not in scores[key], f"duplicate {key} {obs}")
                scores[key][obs] = row
    equal(set(stats), BANKS, "bank grid")
    for key, rows in scores.items():
        try:
            equal(set(rows), {(mode, t) for mode in MODES for t in range(10)}, "score grid")
            verify_rows(rows, stats[key], m)
            if panel == "cifar10" and layer == 5 and key[0] <= 0:
                sample(folder / "sample_{}_{}.npz".format(*key), rows, stats[key], m)
        except Exception as exc:
            raise ValueError(f"{key} - {exc}") from exc
    return constants


def verify(root, only=None):
    reference = {}
    for sub in ([only] if only else ["revcls", "revpatch"]):
        folder = root / sub
        constants = {}
        for suffix in ("scores.csv", "banks.csv", "details.json"):
            equal({p.name for p in folder.glob("*_"+suffix)},
                  {f"{p}_{l}_{suffix}" for p in PANELS for l in LAYERS}, f"{sub} {suffix}")
        equal({p.name for p in folder.glob("sample_*.npz")},
              {f"sample_{d}_{a}.npz" for d, a in BANKS if d <= 0}, f"{sub} samples")
        for panel in PANELS:
            m = 250 if panel == "stl10" else 500
            try:
                data = panel_data(folder, panel, m)
                require(reference.setdefault(panel, data) == data, "token split or audit mismatch")
                for layer in LAYERS:
                    try:
                        current = cell(folder, sub[3:], panel, layer, m)
                        equal(constants.setdefault(layer, current), current, "checkpoint statistics")
                    except Exception as exc:
                        raise ValueError(f"layer {layer} - {exc}") from exc
            except Exception as exc:
                raise ValueError(f"{folder}/{panel} - {exc}") from exc
        print(f"PASS {sub}  12 cells, 936 banks, 28080 scores, 6 sparse replays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--only", choices=["revcls", "revpatch"])
    args = parser.parse_args()
    try:
        verify(args.results, args.only)
    except Exception as exc:
        sys.exit(f"FAIL {exc}")
