"""Exploratory signed twin contrasts on archived glyph codes and matched X banks."""
import argparse
import csv
import gzip
import math
from pathlib import Path

import search  # Sets the one-thread environment before importing NumPy.
import numpy as np
from compare import FACTORS, LEVELS, SEEDS, load_code, write

MODES = ("rms", "binary")
WIDTHS = (1, 512)
GROUPS = ("cal", "gaussian", "learned", "untrained")
TARGET = np.arange(6)
OTHERS = np.array([np.delete(TARGET, k) for k in TARGET])


def contrast(d):
    """Last two axes are target and intervention, respectively."""
    return d[..., TARGET, TARGET] - d[..., TARGET[:, None], OTHERS].mean(-1)


class Glyph(search.Design):
    def __init__(self, y, split):
        super().__init__(y, split, "cpu")
        self.labels = y[self.rows[1]]

    def binary_changes(self, on, phase):
        """Use an integer numerator for exact ties and exact zero contrasts."""
        edges = self.edges[phase]
        sizes = [len(a) for a, _ in edges]
        common = math.lcm(*sizes)
        dtype = object if 6 * common > np.iinfo(np.int64).max else np.int64
        weights = np.array([common // n for n in sizes], dtype=dtype)
        counts = np.stack([(on[:, a] != on[:, b]).sum(1) for a, b in edges], 1)
        weighted = counts * weights[None, :, None]
        numerator = 6 * weighted - weighted.sum(1, keepdims=True)
        return counts / np.array(sizes)[None, :, None], numerator, 5 * common

    def run(self, discovery, test):
        """Callback for search.simulate. Axes are bank, mode, width, target."""
        h = discovery.astype(np.float64)
        rms = np.sqrt(np.einsum("bij,bij->b", h, h) / (h.shape[1] * h.shape[2]))
        if not np.all(np.isfinite(rms) & (rms > 0)):
            raise ValueError("Undefined RMS for an entire discovery bank")
        on = h > 0
        fires = on.sum(1)
        bank = np.arange(len(h))[:, None, None]
        outputs = []
        for binary in (False, True):
            if binary:
                d, rank, denom = self.binary_changes(on, 0)
                scale = np.ones_like(rms)
            else:
                d = self.changes(h, 0)
                scale = rms
                rank = (d - d[:, OTHERS, :].mean(2)) / scale[:, None, None]
            best = rank.argmax(-1)
            idx = np.stack([np.zeros_like(best), best], 1)
            disc = d.swapaxes(1, 2)[bank, idx]
            selected = test.swapaxes(1, 2)[bank, idx]
            selected = selected.reshape(len(h), -1, test.shape[1]).swapaxes(1, 2)
            if binary:
                held, num, test_denom = self.binary_changes(selected > 0, 1)
                ds = rank[bank, TARGET, idx].astype(float) / float(denom)
                ts = num[:, TARGET, np.arange(12).reshape(2, 6)].astype(float) / float(test_denom)
            else:
                held = self.changes(selected.astype(float), 1)
                ds = contrast(disc) / scale[:, None, None]
            held = held.swapaxes(1, 2).reshape(*idx.shape, 6)
            if not binary:
                ts = contrast(held) / scale[:, None, None]
            win = on.swapaxes(1, 2)[bank, idx]
            by_level = np.stack([(win & (self.labels.T == i)).sum(-1)
                                 for i in range(max(LEVELS))], -1)
            outputs.append(dict(index=idx, fires=fires[bank, idx], levels=by_level,
                                scale=scale, disc_D=disc, test_D=held,
                                discovery=ds, test=ts))
        return {key: np.stack([o[key] for o in outputs], 1) for key in outputs[0]}


def archives(root):
    """Find a complete archive set, ignoring partial smoke runs."""
    def locate(names):
        candidates = [p.parent for p in root.rglob(names[0])
                      if all((p.parent / name).is_file() for name in names)]
        if len(candidates) != 1:
            raise ValueError(f"Expected one complete set of {names[0]} and siblings "
                             f"under {root}, found {candidates}")
        return candidates[0]
    return (locate([f"world_{s}.npz" for s in SEEDS]),
            locate([f"codes_{s}_{m}_{i}.npz" for s in SEEDS
                    for m in GROUPS[2:] for i in range(5)]))


def sample(world, audit, seed, pairs):
    with np.load(world / f"world_{seed}.npz", allow_pickle=False) as z:
        y, split, x = z["y"], z["split"], z["X"]
        if not (np.array_equal(z["names"], FACTORS) and
                np.array_equal(y, np.indices(LEVELS).reshape(6, -1).T)):
            raise ValueError(f"Unexpected world labels for seed {seed}")
    design = Glyph(y, split)
    disc, test = design.rows[1:]
    for phase, rows, edges in zip(("discovery", "test"), (disc, test), design.edges):
        for k, (a, _) in enumerate(edges):
            pairs.append(dict(seed=seed, split=phase, target=FACTORS[k],
                              scenes=len(rows), twins=len(a), train=len(design.rows[0]),
                              levels=LEVELS[k], level_sizes=" ".join(map(str,
                              np.bincount(y[rows, k].astype(int), minlength=LEVELS[k])))))
    groups = {GROUPS[p]: search.simulate(design, x, seed, 0, p, n, 2)
              for p, n in enumerate((199, 200))}
    for method in GROUPS[2:]:
        runs = []
        for i in range(5):
            h = load_code(audit / f"codes_{seed}_{method}_{i}.npz", split, 512)
            runs.append(design.run(h[None, disc], h[None, test]))
        groups[method] = {key: np.concatenate([r[key] for r in runs]) for key in runs[0]}
    return groups


def report(seed, groups, raw, cuts, rows):
    q = np.sort(groups["cal"]["test"], axis=0)[189]
    for g, mode in enumerate(MODES):
        for j, width in enumerate(WIDTHS):
            key = dict(seed=seed, mode=mode, width=width)
            for k, target in enumerate(FACTORS):
                cuts.append(dict(**key, target=target, n=199, order=190, cutoff=q[g,j,k]))
            for method, data in groups.items():
                scores = data["test"][:, g, j]
                fires = data["fires"][:, g, j]
                hit = (scores > 0) & (scores > q[g,j])
                single = (scores > 0) & (scores > q[g,0])
                for i, k in np.ndindex(scores.shape):
                    ix = (i, g, j, k)
                    raw.writerow([seed, mode, width, method, i, FACTORS[k],
                                  data["index"][ix], fires[i,k],
                                  *data["levels"][ix], data["scale"][i,g],
                                  data["discovery"][ix], scores[i,k],
                                  int(hit[i,k]) if method != "cal" else "",
                                  *data["disc_D"][ix], *data["test_D"][ix]])
                if method == "cal":
                    continue
                for k, target in enumerate((*FACTORS, "macro")):
                    s = k if k < 6 else slice(None)
                    a, b, f = scores[:, s], hit[:, s], fires[:, s]
                    rows.append(dict(**key, method=method, target=target,
                                     runs=len(scores), n=a.size, beats=b.sum(),
                                     heldout=a.mean(), rate=b.mean(), fires=f.mean(),
                                     silent=(f == 0).mean(), negative=(a < 0).mean(),
                                     positive=(a > 0).mean(), single_rate=single[:, s].mean(),
                                     single_minus_matched=single[:, s].mean()-b.mean()))


def summarize(rows):
    fields = ("mode", "width", "method", "target")
    cells = {}
    for row in rows:
        cells.setdefault(tuple(row[f] for f in fields), {})[row["seed"]] = row
    summary, differences = [], []
    for cell, values in cells.items():
        mode, width, method, target = cell
        contrasts = {"level": None}
        if method != "gaussian":
            contrasts["minus_gaussian"] = (mode, width, "gaussian", target)
        if method == "learned":
            contrasts["minus_untrained"] = (mode, width, "untrained", target)
        if width == 512:
            contrasts["minus_width1"] = (mode, 1, method, target)
        for label, other in contrasts.items():
            for metric in ("heldout", "rate", "fires", "silent", "negative", "positive",
                           "single_rate", "single_minus_matched"):
                key = dict(zip(fields, cell), contrast=label, metric=metric)
                a = np.array([values[s][metric] for s in SEEDS])
                if other is not None:
                    a -= [cells[other][s][metric] for s in SEEDS]
                    differences.extend(dict(**key, seed=s, difference=v)
                                       for s, v in zip(SEEDS, a))
                summary.append(dict(**key, seeds=len(a), mean=a.mean(), sd=a.std(ddof=1)))
    return summary, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    world, audit = archives(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    pairs, cuts, rows = [], [], []
    with gzip.open(args.out / "scores.csv.gz", "wt", newline="", compresslevel=5) as f:
        raw = csv.writer(f)
        raw.writerow("seed mode width method run target index discovery_fires "
                     "fires_0 fires_1 fires_2 fires_3 scale discovery heldout beat".split()
                     + [p + "_D_" + k for p in ("disc", "test") for k in FACTORS])
        for seed in SEEDS:
            report(seed, sample(world, audit, seed, pairs), raw, cuts, rows)
            print(f"Completed seed {seed}", flush=True)
    summary, differences = summarize(rows)
    for name, table in (("pairs", pairs), ("cutoffs", cuts), ("seed_levels", rows),
                        ("seed_differences", differences), ("summary", summary)):
        write(args.out / (name + ".csv"), table)


if __name__ == "__main__":
    main()
