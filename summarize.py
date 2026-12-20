"""Summarize run_panel and optional run_contrast CSV files. See SUMMARY.md."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

PANELS = {"cifar10": 500, "eurosat": 500, "stl10": 250}
CELLS = set(product(("cls", "patch"), PANELS, (2, 5, 8, 11)))
ARMS = ("discovery", "checkpoint", "random", "effective")
PAIRS = [(1, 0), (2, 0), (3, 0), (1, 2), (1, 3), (3, 2)]
EPS = 1e-12
KEY = ["token", "panel", "layer"]
FIELDS = ["scope", *KEY, "bank", "metric", "arm", "minus", "measure",
          "cells", "cell_draws", "mean", "mc_se", "positive_cells", "zero_cells",
          "negative_cells", "positive_draws", "zero_draws", "negative_draws"]


def read_files(root, suffix, fields):
    groups = defaultdict(dict)
    for path in sorted(root.rglob("*_" + suffix + ".csv")):
        with path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cell = row["token"], row["panel"], int(row["layer"])
                draw = int(row["draw"])
                key = tuple(int(row[k]) if k == "target" else row[k] for k in fields)
                group = groups[cell, draw]
                if cell not in CELLS or draw < -1 or key in group:
                    raise ValueError(f"{path} line {reader.line_num} invalid or duplicate {cell, draw, key}")
                group[key] = row
            if reader.line_num <= 1:
                raise ValueError(f"Empty input {path}")
    return groups


def validate(groups, decomposition=False):
    seeds = {}
    labels = {}
    for (cell, draw), group in groups.items():
        targets = {key[-1] for key in group}
        metrics = ("j", "fixed") if decomposition else ("j", "fixed", "sparse")
        arms = ARMS[:2] if draw == -1 else ARMS
        expected = set(product(metrics, targets) if decomposition else product(arms, metrics, targets))
        if (len(targets) != 10 or labels.setdefault(cell, targets) != targets
                or set(group) != expected):
            raise ValueError(f"Incomplete or inconsistent classes, metrics or arms at {cell, draw}")
        seed, = {int(r["seed"]) for r in group.values()}
        if draw >= 0 and (seed < 0 or seeds.setdefault(seed, (cell, draw)) != (cell, draw)):
            raise ValueError(f"Invalid or reused rotation seed {seed} at {cell, draw}")


def mean(values):
    return float(np.mean(list(values)))


def main_values(group, banks, cell, draw):
    m = PANELS[cell[1]]
    arms = ARMS[:2] if draw == -1 else ARMS
    values = {}
    if banks and set(banks) != {(arm,) for arm in arms}:
        raise ValueError(f"Incomplete bank diagnostics at {cell, draw}")
    for arm in arms:
        measures = {}
        for metric in ("j", "fixed", "sparse"):
            rows = [r for (a, k, t), r in sorted(group.items()) if (a, k) == (arm, metric)]
            measures[metric, "discovery_score"] = mean(float(r["discovery"]) for r in rows)
            measures[metric, "test_score"] = mean(float(r["hard"]) for r in rows)
            if metric == "sparse":
                measures[metric, "test_uncapped"] = mean(float(r["test"]) for r in rows)
            for split in ("discovery", "test"):
                counts = np.array([int(r[split + "_positives"]) for r in rows])
                measures[metric, split + "_firing_fraction"] = counts.mean() / (10*m)
                measures[metric, split + "_over_cap_fraction"] = (counts > m).mean()
                measures[metric, split + "_dense_count"] = int((counts > m).sum())
                if metric == "fixed":
                    measures[metric, split + "_zero_boundary_fraction"] = mean(
                        float(r[split + "_cutoff"]) == 0 for r in rows)
        if banks:
            bank = banks[arm,]
            if int(bank["seed"]) != int(rows[0]["seed"]):
                raise ValueError(f"Bank seed mismatch at {cell, draw, arm}")
            for name in ("effective_features", "top_half_count"):
                measures["bank", name] = float(bank[name])
        values[arm] = measures
    result = {(k, a, "", name): x for a, v in values.items() for (k, name), x in v.items()}
    for i, j in PAIRS:
        if max(i, j) < len(arms):
            a, b = arms[i], arms[j]
            for (k, name), x in values[a].items():
                result[k, a, b, name] = x - values[b][k, name]
    return result


def switch_values(group, details, cell, draw):
    if details and set(details) != {(*key, a, b) for key in group
                                    for a in ARMS[:2] for b in ARMS[:2]}:
        raise ValueError(f"Incomplete switch details at {cell, draw}")
    result = {}
    for metric in ("j", "fixed"):
        columns = defaultdict(list)
        for (k, target), row in sorted(group.items()):
            if k != metric:
                continue
            for name in ("score_a", "score_b", "replaced", "delta", "replacement",
                         "rate", "residual", "cancellation", "residual_bound"):
                columns[name].append(float(row[name]))
            for name in ("delta", "replacement", "rate", "residual"):
                columns["abs_" + name].append(abs(float(row[name])))
            columns["cancelling_fraction"].append(float(row["cancellation"]) > EPS)
            if details:
                for a, b in product(ARMS[:2], repeat=2):
                    d = details[k, target, a, b]
                    if any(d[f] != row[f] for f in ("seed", "a", "b")):
                        raise ValueError(f"Switch detail mismatch at {cell, draw, k, target}")
                    for name in ("tv", "bound"):
                        columns[name].append(float(d[name]))
                    columns["abs_gap"].append(abs(float(d["gap"])))
        for name, xs in columns.items():
            result[metric, "checkpoint", "discovery", name] = mean(xs)
    return result


def signs(x):
    arr = np.asarray(x)
    pos, neg = int((arr > EPS).sum()), int((arr < -EPS).sum())
    return pos, arr.size - pos - neg, neg


def summarize(data):
    # One value per series and draw, then one independent variance per cell.
    grouped = defaultdict(lambda: defaultdict(list))
    for (cell, draw), values in sorted(data.items()):
        bank = "unrotated" if draw == -1 else "rotated"
        for series, value in values.items():
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite value at {cell, draw, series}")
            grouped[bank, series][cell].append(value)
    output = []
    for (bank, series), cells in sorted(grouped.items()):
        scopes = defaultdict(list)
        for cell, xs in cells.items():
            variance = np.var(xs, ddof=1)/len(xs) if len(xs) > 1 else None
            record = (np.mean(xs), variance, xs)
            scopes["overall", "", "", ""].append(record)
            scopes["cell", *cell].append(record)
            for i, key in enumerate(KEY):
                where = ["", "", ""]
                where[i] = cell[i]
                scopes[key, *where].append(record)
        for scope, records in sorted(scopes.items()):
            means, variances, draws = zip(*records)
            n = len(records)
            se = "" if None in variances else np.sqrt(sum(variances))/n
            flat = np.concatenate(draws)
            output.append(dict(zip(FIELDS, (*scope, bank, *series, n, len(flat),
                                            np.mean(means), se, *signs(means), *signs(flat)))))
    return output


AUDIT = [*KEY, "draw", "metric", "target", "arm", "main_seed", "switch_seed",
         "main_feature", "switch_feature", "main_test", "switch_test", "switch_minus_main", "status"]


def reconcile(main, switch):
    if not switch:
        return []
    out = []
    for identity in sorted(set(main) | set(switch)):
        group, rerun = main.get(identity, {}), switch.get(identity, {})
        keys = set(rerun) | {(k, t) for a, k, t in group if k != "sparse"}
        for k, t in sorted(keys):
            for arm, letter in zip(ARMS, "ab"):
                r, s = group.get((arm, k, t), {}), rerun.get((k, t), {})
                flags = []
                diff = ""
                if not r or not s:
                    flags.append("missing_main" if not r else "missing_switch")
                else:
                    diff = float(s["score_" + letter]) - float(r["test"])
                    if int(r["seed"]) != int(s["seed"]):
                        flags.append("seed")
                    if int(r["feature"]) != int(s[letter]):
                        flags.append("feature")
                    if not abs(diff) <= EPS:
                        flags.append("score")
                cell, draw = identity
                out.append(dict(zip(AUDIT, (*cell, draw, k, t, arm, r.get("seed"), s.get("seed"),
                    r.get("feature"), s.get(letter), r.get("test"), s.get("score_" + letter),
                    diff, "+".join(flags) or "match"))))
    return out


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def headline(main, switch, audit, coverage):
    lines = ["# Mirages in the Machine", "",
             "Means weight observed cells equally. ± gives one conditional Monte Carlo SE "
             "over rotations with images, splits and fits fixed. Unrotated results are descriptive. "
             "Cell signs describe variation across settings, not independent replications.", ""]
    for source in ("main", "switch"):
        rows = [r for r in coverage if r["source"] == source]
        present = sum(r["present"] for r in rows)
        complete = sum(r["complete"] for r in rows)
        lines.append(f"- {source.capitalize()} data cover {present}/24 cells. "
                     f"{complete} have the unrotated bank and all 19 rotations.")
        if present:
            missing = sum(r["missing_aux"] for r in rows)
            if missing:
                aux = "bank diagnostics" if source == "main" else "TV details"
                lines.append(f"- {missing} cell draws lack {aux}. Those measures use available rows only.")
    if not main:
        lines += ["", "No main scores found."]
    if audit:
        missing = sum(r["status"].startswith("missing") for r in audit)
        matched = sum(r["status"] == "match" for r in audit)
        lines += ["", f"Endpoint audit found {matched} matches, {len(audit)-missing-matched} "
                  f"mismatches and {missing} unpaired endpoints. See reconciliation.csv. "
                  "Each summary retains its own source values."]
    else:
        lines += ["", "No decomposition available. Endpoint comparison was skipped."]

    def show(r):
        x = f'{r["mean"]:.5f}'
        return x if r["mc_se"] == "" else x + f' ± {r["mc_se"]:.5f}'

    def label(r):
        return r["token"] or r["panel"] or (f'Layer {r["layer"]}' if r["layer"] else "Overall")

    if main:
        lines += ["", "## Primary comparison", "",
                  "Rotated held-out fixed-coverage J, checkpoint minus discovery. "
                  "Signs count cell means in positive, zero and negative order.", "",
                  "| Group | Cells | Difference | + / 0 / − |", "|---|---:|---:|---:|"]
        for r in main:
            if (r["scope"] != "cell" and r["bank"] == "rotated" and r["metric"] == "fixed"
                    and r["measure"] == "test_score" and r["arm"] == "checkpoint"
                    and r["minus"] == "discovery"):
                lines.append(f'| {label(r)} | {r["cells"]} | {show(r)} | {r["positive_cells"]} / '
                             f'{r["zero_cells"]} / {r["negative_cells"]} |')
        for bank in ("rotated", "unrotated"):
            table = {(r["metric"], r["measure"], r["arm"], r["minus"]): show(r)
                     for r in main if r["scope"] == "overall" and r["bank"] == bank}
            if not table:
                continue
            lines += ["", f"## {bank.capitalize()} held-out results", "",
                      "| Arm or difference | J | Fixed J | Strict sparse J | Uncapped sparse J | Sparse over cap |",
                      "|---|---:|---:|---:|---:|---:|"]
            for a, b in [(a, "") for a in ARMS] + [(ARMS[i], ARMS[j]) for i, j in PAIRS]:
                if ("j", "test_score", a, b) in table:
                    vals = [table[k, "test_score", a, b] for k in ("j", "fixed", "sparse")]
                    vals += [table["sparse", name, a, b] for name in ("test_uncapped", "test_over_cap_fraction")]
                    lines.append("| " + " | ".join([a + (" − " + b if b else ""), *vals]) + " |")
    if switch:
        lines += ["", "## Exploratory decomposition", "",
                  "Checkpoint minus discovery. Changed is the fraction of winner IDs replaced. "
                  "Cancellation measures opposing component magnitudes within a target. "
                  "These descriptive terms do not identify causal effects.", "",
                  "| Bank | Metric | Cells | Changed | Difference | Replacement | Rate | Residual | Cancellation |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for bank, metric in product(("rotated", "unrotated"), ("j", "fixed")):
            table = {r["measure"]: r for r in switch if r["scope"] == "overall"
                     and r["bank"] == bank and r["metric"] == metric}
            if table:
                vals = [show(table[name]) for name in ("replaced", "delta", "replacement",
                                                       "rate", "residual", "cancellation")]
                lines.append(f'| {bank} | {metric} | {table["delta"]["cells"]} | ' + " | ".join(vals) + " |")
    lines += ["", "See coverage.csv for missing draws and the summary CSVs for all measures. "
              "A missing rotation SE means fewer than two draws in at least one contributing cell.", ""]
    return "\n".join(lines)


def run(root, out):
    main = read_files(root, "scores", ("arm", "metric", "target"))
    banks = read_files(root, "banks", ("arm",))
    switch = read_files(root, "contrast", ("metric", "target"))
    details = read_files(root, "detail", ("metric", "target", "arm", "origin"))
    validate(main)
    validate(switch, True)
    coverage = []
    summaries = []
    for source, groups, aux, compute in (("main", main, banks, main_values),
                                         ("switch", switch, details, switch_values)):
        for cell in sorted(CELLS):
            draws = {d for c, d in groups if c == cell}
            coverage.append(dict(source=source, token=cell[0], panel=cell[1], layer=cell[2],
                                 present=int(bool(draws)), complete=int(draws == set(range(-1, 19))),
                                 unrotated=int(-1 in draws), rotations=len(draws - {-1}),
                                 draw_ids=" ".join(map(str, sorted(draws))),
                                 missing_aux=sum((cell, d) not in aux for d in draws),
                                 orphan_aux=sum(c == cell and d not in draws for c, d in aux)))
        summaries.append(summarize({key: compute(group, aux.get(key), *key)
                                    for key, group in groups.items()}))
    audit = reconcile(main, switch)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "coverage.csv", list(coverage[0]), coverage)
    write_csv(out / "main.csv", FIELDS, summaries[0])
    write_csv(out / "decomposition.csv", FIELDS, summaries[1])
    write_csv(out / "reconciliation.csv", AUDIT, audit)
    (out / "summary.md").write_text(headline(*summaries, audit, coverage), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("analysis"))
    args = parser.parse_args()
    run(args.results, args.out)
