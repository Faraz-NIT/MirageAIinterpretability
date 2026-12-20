"""Compare stored audit codes with seed-specific X search banks."""
import search  # Sets one-thread environment before NumPy import.
import argparse
import csv
from pathlib import Path
import numpy as np

SEEDS = range(2, 7)
METHODS = ("learned", "frozen_encoder", "frozen_decoder", "untrained")
FACTORS = search.FACTORS
WIDTHS = search.WIDTHS
RULES = search.RULES
LEVELS = (4, 4, 3, 4, 4, 4)


def check(ok, context):
    if not ok:
        raise ValueError(str(context))


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def references(folder):
    """Recover eligibility from actual discovery winners, including flat tests."""
    data = {}
    for seed in SEEDS:
        with np.load(folder / f"search_{seed}_X.npz", allow_pickle=False) as z:
            for field, labels in zip(("rules", "widths", "factors"), (RULES, WIDTHS, FACTORS)):
                check(np.array_equal(z[field], labels), (seed, field))
            for phase, field in (("cal", "cal"), ("eval", "evaluation")):
                a = z[field].astype(float)
                check(a.shape[1:] == (2, 4, 6) and len(a) > 0 and
                      (phase != "cal" or len(a) == 199) and
                      np.all((0 <= a) & (a <= 1)), (seed, phase))
                data[seed, phase] = a, np.full((len(a), 2), -1, int)
    with (folder / "search_scores.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            seed = int(row["seed"])
            if (seed not in SEEDS or row["representation"] != "X" or
                    row["width"] != "1" or row["factor"] != FACTORS[0]):
                continue
            a, flags = data[seed, row["phase"]]
            i, g = int(row["bank"]), RULES.index(row["rule"])
            flag = int(row["eligible"])
            check(0 <= i < len(a) and flags[i,g] == -1 and flag in (0,1)
                  and int(row["index"]) == flag-1 and
                  float(row["test_share"]) == a[i,g,0,0], row)
            flags[i,g] = flag
    for key, (a, flags) in data.items():
        check((flags >= 0).all() and (a[:,:,0][flags == 0] == 0).all(), key)
    return data


def load_code(path, split, width):
    with np.load(path, allow_pickle=False) as z:
        check(np.array_equal(z["shape"], (3072, width)), path)
        for tag, code in (("discovery", 1), ("test", 2)):
            check(np.array_equal(z[tag+"_index"], np.flatnonzero(split == code)), path)
        h = np.zeros((3072, width), np.float32)
        i, j, v = z["image"], z["feature"], z["value"]
        check(i.shape == j.shape == v.shape and (i >= 0).all() and (j >= 0).all()
              and np.isfinite(v).all() and (v > 0).all(), path)
        h[i,j] = v
        check(np.count_nonzero(h) == len(v) and (h > 0).sum(1).max() <= 16, path)
        return h


def score(h, design):
    d, t = design.rows[1:]
    result = design.run(h[None,d], h[None,t])
    return result["test"][0], result["eligible"][0,:,0] > 0


def controls(folder, seed, y, split, design):
    path = folder / f"codes_{seed}_oracle_0.npz"
    h = load_code(path, split, 23)
    truth = np.concatenate([np.eye(n)[y[:,k]] for k,n in enumerate(LEVELS)], axis=1)
    check(np.array_equal(h, truth), path)
    padded = np.pad(h, ((0,0), (0,489)))
    rng = np.random.default_rng([591703, seed])
    scores, flags = [], []
    for _ in range(200):
        order = rng.permutation(512)
        s, f = score(padded[:,order], design)
        labels = np.r_[np.repeat(np.arange(6), LEVELS), np.full(489, -1)][order]
        expected = np.array([np.isin(np.arange(6), labels[:m]) for m in WIDTHS])
        check((s == expected).all() and (f == (order[0] < 23)).all(), path)
        scores.append(s)
        flags.append(f)
    return np.array(scores, float), np.array(flags)


def samples(args, seed, refs, raw):
    with np.load(args.world / f"world_{seed}.npz", allow_pickle=False) as z:
        y, split = z["y"], z["split"]
        check(np.array_equal(z["names"], FACTORS) and
              np.array_equal(y, np.indices(LEVELS).reshape(6,-1).T), seed)
    design = search.Design(y, split, "cpu")
    ev, flags = refs[seed, "eval"]
    result = {"gaussian": (ev, flags.astype(bool))}
    runs = None
    for method in METHODS:
        files = sorted(args.audit.glob(f"codes_{seed}_{method}_*.npz"),
                       key=lambda p: int(p.stem.split("_")[-1]))
        ids = [int(p.stem.split("_")[-1]) for p in files]
        check(ids and ids == list(range(len(ids))) and (runs is None or runs == ids),
              (seed, method, ids))
        runs = ids
        scores, flags = [], []
        for run, path in enumerate(files):
            s, f = score(load_code(path, split, 512), design)
            scores.append(s)
            flags.append(f)
            for g, rule in enumerate(RULES):
                for j, width in enumerate(WIDTHS):
                    raw.append(dict(seed=seed, method=method, run=run, rule=rule,
                                    width=width, first_eligible=int(f[g]),
                                    **dict(zip(FACTORS, map(float, s[g,j])))))
        result[method] = np.array(scores, float), np.array(flags)
    result["oracle"] = controls(args.audit, seed, y, split, design)
    return result


def compare(seed, refs, groups, cuts, diagnostic):
    cal, flags = refs[seed, "cal"]
    rows = []
    for g, rule in enumerate(RULES):
        for j, width in enumerate(WIDTHS):
            key = dict(seed=seed, rule=rule, width=width)
            single, matched = cal[:,g,0], cal[:,g,j]
            eligible = single[flags[:,g] == 1]
            check(len(eligible), key)
            maximum = matched.max(1, keepdims=True)
            thresholds = {}
            for name, a in (("single", single), ("eligible_single", eligible),
                            ("matched", matched), ("max6", maximum)):
                q = np.sort(a, axis=0)[(95*len(a)-1)//100]
                thresholds[name] = q
                for target, v in zip(("any",) if name == "max6" else FACTORS, q):
                    cuts.append(dict(**key, reference=name, target=target, n=len(a), q95=v))
            base = groups["gaussian"][0][:,g,j]
            subset = base[groups["gaussian"][1][:,g]]
            check(len(subset), key)
            observations = {m: a[:,g,j] for m,(a,_) in groups.items()}
            observations["gaussian_first_eligible"] = subset
            for method, x in observations.items():
                check(((x >= 0) & (x <= 1)).all(), (method, key))
                if method == "learned":
                    for k, factor in enumerate(FACTORS):
                        diagnostic.append(dict(**key, factor=factor, learned=x[:,k].mean(),
                            gaussian=base[:,k].mean(), delta=x[:,k].mean()-base[:,k].mean(),
                            matched_q95=thresholds["matched"][k],
                            excess=x[:,k].mean()-thresholds["matched"][k]))
                events = {name: x > q for name,q in thresholds.items()}
                for name, hit in events.items():
                    rates = hit.mean(0)
                    for target, count, rate in zip(FACTORS, hit.sum(0), rates):
                        rows.append(dict(**key, method=method, reference=name, target=target,
                                         n=len(x), hits=count, rate=rate))
                    rows.append(dict(**key, method=method, reference=name, target="macro",
                                     n=len(x), hits="", rate=rates.mean()))
                    any_hit = hit.any(1)
                    rows.append(dict(**key, method=method, reference=name, target="any",
                                     n=len(x), hits=any_hit.sum(), rate=any_hit.mean()))
    return rows


def summarize(rows):
    fields = ("rule", "width", "method", "reference", "target")
    cells = {tuple(r[k] for k in fields)+(r["seed"],): r["rate"] for r in rows}
    pairs, summary = [], []
    for cell in dict.fromkeys(k[:-1] for k in cells):
        rule, width, method, ref, target = cell
        contrasts = {"rate": None}
        if method != "gaussian":
            contrasts["minus_gaussian"] = (rule,width,"gaussian",ref,target)
        if method == "learned":
            for other in METHODS[1:]:
                contrasts["minus_"+other] = (rule,width,other,ref,target)
        if ref in ("single", "eligible_single"):
            contrasts["minus_matched"] = (rule,width,method,"matched",target)
        if width != 1:
            contrasts["minus_width1"] = (rule,1,method,ref,target)
        for label, other in contrasts.items():
            key = dict(zip(fields, cell), contrast=label)
            values = []
            for seed in SEEDS:
                v = cells[cell+(seed,)]
                if other:
                    v -= cells[other+(seed,)]
                    pairs.append(dict(**key, seed=seed, difference=v))
                values.append(v)
            summary.append(dict(**key, seeds=len(values), mean=np.mean(values),
                                minimum=min(values), maximum=max(values)))
    return pairs, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("world", "audit", "search", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    refs = references(args.search)
    cuts, raw, rates, diagnostic = [], [], [], []
    for seed in SEEDS:
        groups = samples(args, seed, refs, raw)
        rates.extend(compare(seed, refs, groups, cuts, diagnostic))
    pairs, summary = summarize(rates)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("cutoffs",cuts), ("audit_scores",raw), ("seed_rates",rates),
                       ("seed_differences",pairs), ("summary",summary), ("diagnostic",diagnostic)):
        write(args.out / (name+".csv"), rows)


if __name__ == "__main__":
    main()
