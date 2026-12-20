"""Compare the retraced block-5 CIFAR-10 CLS search to its GPU records."""
import argparse
import csv
from itertools import product
import math
from pathlib import Path


def read(path, gpu):
    table = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if gpu:
                if row["draw"] != "-1":
                    continue
                if (row["token"], row["panel"], row["layer"]) != ("cls", "cifar10", "5"):
                    raise ValueError(f"Unexpected comparison source in {path}")
            key = row["arm"], row["metric"], int(row["target"])
            if key in table:
                raise ValueError(f"Duplicate row {key}")
            if not 0 <= int(row["feature"]) < 49152:
                raise ValueError(f"Invalid feature {key}")
            table[key] = row
    if set(table) != set(product(("discovery", "checkpoint"), ("j", "fixed", "sparse"), range(10))):
        raise ValueError(f"Expected both arms, three scores and all ten targets in {path}")
    return table


def compare(cpu, gpu, verbose=False):
    a, b = read(cpu, False), read(gpu, True)
    changed = {x: 0 for x in ("feature", "discovery", "test", "hard",
                              "discovery_positives", "test_positives")}
    maxima = {}
    for key in sorted(a):
        differences = []
        for field in changed:
            x, y = float(a[key][field]), float(b[key][field])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"Nonfinite {field} at {key}")
            err = abs(x - y)
            maxima[field] = max(maxima.get(field, 0), err)
            if err > 1e-12:
                changed[field] += 1
                differences.append(f"{field}={x:.12g}/{y:.12g}")
        if verbose and differences:
            print(key, "CPU/GPU", *differences)
    print("CIFAR-10 block 5 CLS, native orientation. Numeric tolerance 1e-12.")
    for field, n in changed.items():
        tail = "" if field == "feature" else f", max absolute difference {maxima[field]:.12g}"
        print(f"{field}: {n}/{len(a)} differing{tail}")
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, default=Path("results/cpu_replay.csv"))
    parser.add_argument("--gpu", type=Path, default=Path("results/revcls/cifar10_5_scores.csv"))
    parser.add_argument("--verbose", action="store_true", help="List nonmatching rows")
    parser.add_argument("--strict", action="store_true", help="Fail if any reported field differs")
    args = parser.parse_args()
    changes = compare(args.cpu, args.gpu, args.verbose)
    if args.strict and any(changes.values()):
        raise SystemExit("CPU endpoints differ. Inspect --verbose output.")
