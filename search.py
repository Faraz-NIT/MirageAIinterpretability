"""Frozen discovery search and independent random-bank calibration.

CPU uses NumPy. CUDA imports torch lazily. No world module is needed.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
from pathlib import Path
import numpy as np

WIDTHS = (1, 8, 64, 512)
RULES = ("floor01", "unrestricted")
FACTORS = ("shape", "colour", "size", "x", "y", "background")
STREAM = 735921


def pairs(y, split, code):
    """Enumerate all unordered twins in one split, indexing its local rows."""
    local = y[split == code]
    result = []
    for k in range(6):
        groups = {}
        edges = []
        for i, key in enumerate(np.delete(local, k, axis=1)):
            earlier = groups.setdefault(tuple(key), [])
            edges.extend((j, i) for j in earlier)
            earlier.append(i)
        if not edges:
            raise ValueError(f"No twins for split {code}, factor {k}")
        result.append(np.asarray(edges, dtype=np.int64).T.copy())
    return result


class Design:
    """Cache pair indices and run identical selection rules on either backend."""
    def __init__(self, y, split, device):
        y, split = np.asarray(y), np.asarray(split)
        if (y.shape != (3072, 6) or split.shape != (3072,) or
                not np.isin(split, [0, 1, 2]).all() or not (split == 0).any()
                or len(np.unique(y, axis=0)) != len(y)):
            raise ValueError("Expected unique factorial rows and split codes 0,1,2")
        self.device = device
        self.t = None
        if device != "cpu":
            import torch
            self.t = torch
        self.rows = [np.flatnonzero(split == i) for i in range(3)]
        self.floor = (len(self.rows[1]) + 99) // 100
        self.edges = [[(self.array(a), self.array(b)) for a, b in pairs(y, split, c)]
                      for c in (1, 2)]

    def array(self, a):
        """Transfer an array without changing dtype."""
        return self.t.as_tensor(a, device=self.device) if self.t else np.asarray(a)

    def stack(self, seq, axis):
        return self.t.stack(seq, dim=axis) if self.t else np.stack(seq, axis=axis)

    def changes(self, h, phase):
        """Return [bank, factor, candidate] mean absolute twin changes."""
        return self.stack([abs(h[:, a, :] - h[:, b, :]).mean(1)
                           for a, b in self.edges[phase]], 1)

    def run(self, discovery, test):
        """Select on discovery, then gather only frozen winners for test.

        Inputs have axes bank, local scene, feature. Outputs have axes bank,
        activity rule, prefix, target factor, with a final intervention axis
        for changes. Missing winners have index -1 and zero measurements.
        """
        t = self.t
        batch = len(discovery)
        d = self.changes(discovery, 0)
        total = d.sum(1)
        share = d / (total + (total == 0))[:, None, :]
        fires = (discovery > 0).sum(1)
        choices, counts = [], []
        for minimum in (self.floor, 0):
            ok = (fires >= minimum) & (total > 0)
            ranked = t.where(ok[:, None, :], share, -1.0) if t else np.where(
                ok[:, None, :], share, -1.0)
            for m in WIDTHS:
                count = ok[:, :m].sum(1)
                best = ranked[:, :, :m].argmax(2)
                choices.append(best - (count[:, None] == 0) * 1)
                counts.append(count)
        idx = self.stack(choices, 1).reshape(batch, 2, 4, 6)
        valid = idx >= 0
        safe = idx * valid
        bank = self.array(np.arange(batch))[:, None, None, None]
        target = self.array(np.arange(6))[None, None, None, :]
        # Advanced indexing broadcasts bank and feature over local test scenes.
        selected = test.transpose(1, 2) if t else test.swapaxes(1, 2)
        selected = selected[bank, safe].reshape(batch, -1, test.shape[1])
        selected = selected.transpose(1, 2) if t else selected.swapaxes(1, 2)
        change = self.changes(selected, 1)
        change = change.transpose(1, 2) if t else change.swapaxes(1, 2)
        change = change.reshape(batch, 2, 4, 6, 6) * valid[..., None]
        denom = change.sum(-1)
        num = change.diagonal(dim1=-2, dim2=-1) if t else change.diagonal(
            axis1=-2, axis2=-1)
        result = dict(index=idx, eligible=self.stack(counts, 1).reshape(batch, 2, 4),
                      fires=fires[bank, safe] * valid,
                      discovery=share[bank, target, safe] * valid,
                      test=num / (denom + (denom == 0)), changes=change)
        return {k: v.detach().cpu().numpy() if t else v for k, v in result.items()}


def search(h, y, split):
    """Score one nonnegative [3072,512] NumPy or torch code matrix.

    Returns NumPy arrays. See search.md for axes and calibration example.
    Torch tensors stay on their original device for scoring.
    """
    if hasattr(h, "detach"):
        h = h.detach().float()
        if h.device.type == "cpu":
            h = h.numpy()
    device = str(h.device) if hasattr(h, "detach") else "cpu"
    design = Design(y, split, device)
    if device == "cpu":
        h = np.asarray(h, dtype=np.float32)
    xp = design.t or np
    if h.shape != (3072, 512) or not xp.isfinite(h).all() or (h < 0).any():
        raise ValueError("Expected finite nonnegative [3072,512] codes")
    a, b = [h[design.array(r)][None] for r in design.rows[1:]]
    return {k: v[0] for k, v in design.run(a, b).items()}


def rank_p(cal, observed):
    """Upper-tail plus-one Monte Carlo p, calibration banks on axis zero."""
    cal = np.asarray(cal)
    return (1 + (cal >= observed).sum(axis=0)) / (len(cal) + 1)


def simulate(design, x, seed, rep, phase, n, batch_size):
    """Independent keyed spherical banks with fixed full-width competition."""
    t = design.t
    if x.shape != (3072, 64) or not np.isfinite(x).all():
        raise ValueError("Invalid representation")
    train, disc, test = design.rows
    z = design.array(np.asarray(x[np.r_[disc, test]] - x[train].mean(0),
                                dtype=np.float32))
    blocks = []
    for start in range(0, n, batch_size):
        weights = []
        for i in range(start, min(start + batch_size, n)):
            rng = np.random.default_rng([STREAM, seed, rep, phase, i])
            w = rng.standard_normal((512, 64), dtype=np.float32)
            weights.append(w / np.linalg.norm(w, axis=1, keepdims=True))
        w = design.array(np.stack(weights))
        if t:
            logits = z @ w.transpose(1, 2)
            values, indices = logits.topk(16, dim=-1, sorted=False)
            h = logits.zero_().scatter_(2, indices, values.relu())
        else:
            logits = z @ w.swapaxes(1, 2)
            indices = np.argpartition(logits, -16, axis=2)[:, :, -16:]
            h = np.zeros_like(logits)
            np.put_along_axis(h, indices, np.maximum(
                np.take_along_axis(logits, indices, axis=2), 0), axis=2)
        blocks.append(design.run(h[:, :len(disc)], h[:, len(disc):]))
    return {k: np.concatenate([r[k] for r in blocks]) for k in blocks[0]}


def report(writers, seed, key, design, cal, ev):
    """Write all scores and audit single, matched and full-search cutoffs."""
    raw, summary, counts = writers
    for phase, rows, edges in zip(("discovery", "test"), design.rows[1:], design.edges):
        for factor, (a, _) in zip(FACTORS, edges):
            counts.writerow([seed, key, phase, factor, len(rows), len(a),
                             len(design.rows[0]), design.floor])
    for g, rule in enumerate(RULES):
        for j, width in enumerate(WIDTHS):
            for k, factor in enumerate(FACTORS):
                label = [seed, key, rule, width, factor]
                s = (slice(None), g, j, k)
                obs = ev["test"][s]
                p = rank_p(cal["test"][s][:, None], obs)
                for phase, data in (("cal", cal), ("eval", ev)):
                    for i, value in enumerate(data["test"][s]):
                        ix = (i, g, j, k)
                        raw.writerow(label + [phase, i, data["eligible"][i,g,j],
                            data["index"][ix], data["fires"][ix], float(data["discovery"][ix]),
                            float(value), p[i] if phase == "eval" else "",
                            *map(float, data["changes"][ix])])
                for reference, r in (("single", 0), ("matched", j), ("full", 3)):
                    null = cal["test"][:, g, r, k]
                    q = np.sort(null)[(95 * len(null) - 1) // 100]
                    hits = int((obs > q).sum())
                    reject = int((p <= .05).sum())
                    summary.writerow(label + [reference, WIDTHS[r], len(null), len(obs),
                        float(q), hits, hits / len(obs), reject, reject / len(obs),
                        int((cal["index"][:,g,r,k] < 0).sum()),
                        int((ev["index"][s] < 0).sum()),
                        int(((ev["index"][s] >= 0) &
                             (ev["changes"][s].sum(-1) == 0)).sum())])


def main():
    """Run each model and representation separately, writing portable evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("world", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--cal", type=int, default=199)
    parser.add_argument("--eval", type=int, default=200)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    batch = args.batch if args.batch is not None else (32 if args.device == "cuda" else 2)
    if min(batch, args.cal, args.eval) < 1:
        parser.error("Use positive batch and bank counts")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.device == "cuda":
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
    with (args.out/"search_scores.csv").open("w", newline="") as f, \
         (args.out/"search_summary.csv").open("w", newline="") as g, \
         (args.out/"search_pairs.csv").open("w", newline="") as h:
        writers = [csv.writer(file) for file in (f, g, h)]
        common = "seed representation rule width factor ".split()
        writers[0].writerow(common + "phase bank eligible index discovery_fires discovery_share test_share matched_p".split()
                            + ["D_" + k for k in FACTORS])
        writers[1].writerow(common + ("reference reference_width n_cal n_eval q95 violations rate "
            "matched_rejections matched_rate reference_missing eval_missing eval_flat_selected").split())
        writers[2].writerow("seed representation split factor scenes pairs train_scenes discovery_floor".split())
        for seed in args.seeds:
            with np.load(args.world/f"world_{seed}.npz", allow_pickle=False) as data:
                design = Design(data["y"], data["split"], args.device)
                for rep, key in enumerate(("X", "X0")):
                    cal, ev = [simulate(design, data[key], seed, rep, phase, n, batch)
                               for phase, n in enumerate((args.cal, args.eval))]
                    np.savez(args.out/f"search_{seed}_{key}.npz",
                             cal=cal["test"], evaluation=ev["test"],
                             rules=RULES, widths=WIDTHS, factors=FACTORS)
                    report(writers, seed, key, design, cal, ev)
                    for file in (f, g, h):
                        file.flush()


if __name__ == "__main__":
    main()
