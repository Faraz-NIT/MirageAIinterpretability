"""Synthetic tests only. No campaign files or production scorer required."""
import csv
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest

import verify_revision as v
import numpy as np


class Tests(unittest.TestCase):
    def test_dense_oracle(self):
        rng = np.random.default_rng(815)
        m, width = 4, 17
        y = np.tile(np.repeat(np.arange(10), m), 2)
        for iteration in range(8):
            x = rng.integers(0, 4, size=(len(y), width)).astype("f")
            x[rng.random(x.shape) < .8] = 0
            x[:, 0] = 0
            x[:, 1] = 2
            x[:40, 2:4] = 0
            x[:m, 2:4] = 3
            x[40:, 2] = 1
            if iteration == 0:
                x.fill(0)
            ids = np.broadcast_to(np.arange(width), x.shape)
            winners, obs, diag = v.reconstruct(ids, x, y, width)
            self.assertEqual(diag["total_firings"], np.count_nonzero(x[:40]))
            for t in range(10):
                items = {}
                for h, sl in zip(v.HALVES, (slice(40), slice(40, None))):
                    target = y[sl] == t
                    for u, col in enumerate(x[sl].T):
                        cut = sorted(col, reverse=True)[m-1]
                        size = int(sum(col == cut))
                        slots = m-int(sum(col > cut))
                        num = sum(size if a > cut else slots if a == cut else 0
                                  for a in col[target])
                        items[h, u] = (sum(col > 0), sum(col[target] > 0), cut, size, slots, num)
                for mode in v.MODES:
                    ranks = {}
                    for u in range(width):
                        p, tp, _, size, _, num = items["discovery", u]
                        if mode != "sparse" or p <= m:
                            ranks[u] = Fraction(num, size) if mode == "fixed" else 10*tp-p
                    unit = max(ranks, key=ranks.get)
                    self.assertEqual(winners[mode, t], unit)
                    for h in v.HALVES:
                        self.assertEqual(obs[(mode, t), h], items[h, unit])

    def test_ties(self):
        row = dict(positives=7, tp=3, fp=4, cutoff=1, ties=4, tie_slots=2,
                   fractional_tp=2.5, j=3/4-4/36, fixed=2.5/4-1.5/36)
        def check():
            v.observation({"test_"+k: val for k, val in row.items()}, "test", 4)
        check()
        row.update(fractional_tp=2.25, fixed=2.25/4-1.75/36)
        with self.assertRaisesRegex(ValueError, "divisibility"):
            check()

    def test_full_grid(self):
        with tempfile.TemporaryDirectory(dir=".") as name:
            root = Path(name)
            for sub in ("revcls", "revpatch"):
                make_fixture(root/sub)
            v.verify(root)
            path = root/"revpatch"/"eurosat_11_banks.csv"
            original = path.read_text()
            path.write_text(original.replace("20591400", "20591401", 1))
            with self.assertRaisesRegex(ValueError, "pairing"):
                v.verify(root, "revpatch")
            path.write_text(original)
            path = root/"revcls"/"cifar10_5_scores.csv"
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            bankfile = path.with_name("cifar10_5_banks.csv")
            with bankfile.open() as stream:
                stats = next(csv.DictReader(stream))
            group = {(r["metric"], int(r["target"])): r for r in rows[:30]}
            with self.assertRaisesRegex(ValueError, "fixed mean"):
                v.verify_rows(group, dict(stats, fixed=0.1), 500)
            with self.assertRaisesRegex(ValueError, "ID digest"):
                v.sample(path.with_name("sample_-1_checkpoint.npz"), group,
                         dict(stats, ids_hash="a"*64), 500)
            # One selected sparse feature fires on 501 test images, with all
            # 500 target images strictly above the weakest firing.
            sparse = group["sparse", 0]
            before = sparse.copy()
            sparse.update(feature=0, discovery_positives=500, discovery_tp=500,
                          discovery_j=1, discovery_fixed=1, discovery=1,
                          discovery_cutoff=1, discovery_ties=500, discovery_fractional_tp=500,
                          test_positives=501, test_tp=500, test_fp=1,
                          test_fractional_tp=500, test_j=1-1/4500, test_fixed=1,
                          test_cutoff=1, test_ties=500, test_tie_slots=500, test=1-1/4500)
            # All three rules report the same unit for this target.
            for mode in v.MODES:
                group[mode, 0].update(sparse, metric=mode,
                                      hard=0 if mode=="sparse" else 1 if mode=="fixed" else 1-1/4500,
                                      test=1 if mode=="fixed" else 1-1/4500)
            for mode in v.MODES:
                for t in range(1, 10):
                    group[mode, t]["feature"] = 1
            altered = dict(stats, total_firings=500, active_features=1, effective_features=1,
                           top_half_count=1, top_share=1, active_mean=1001/10000, j=(1-1/4500)/10, fixed=.1)
            v.verify_rows(group, altered, 500)
            sparse["hard"] = sparse["test"]
            with self.assertRaisesRegex(ValueError, "hard"):
                v.verify_rows(group, altered, 500)
            for mode in v.MODES:
                group[mode, 0].update(before, metric=mode)
            for r in rows[:30]:
                r["feature"] = 1
            write(path, v.SCORES, rows)
            with self.assertRaisesRegex(ValueError, "winner"):
                v.verify(root, "revcls")


def write(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_fixture(folder):
    folder.mkdir()
    token = folder.name[3:]
    ids = np.tile(np.arange(64, dtype="uint16"), (10000, 1))
    values = np.zeros(ids.shape, dtype="f")
    y = np.tile(np.repeat(np.arange(10, dtype="i8"), 500), 2)
    for d, a in v.BANKS:
        if d <= 0:
            np.savez_compressed(folder/f"sample_{d}_{a}.npz", ids=ids, values=values, y=y)
    for i, panel in enumerate(v.PANELS):
        m = 250 if i == 2 else 500
        n = v.SOURCES[panel][0]
        sources = [panel] if i else [panel, "cifar10_old", "cifar100_old"]
        audit = dict(dataset=panel, classes=v.CLASSES[panel], source_rows=n, seed=723813,
                     per_class_per_half=m, kept=20*m, duplicate_rows=0, historical_matches=0,
                     eligible_by_class=[n//10]*10, rgb_sha256="a"*64,
                     row_id_sha256=v.digest(np.arange(20*m, dtype="<i8")),
                     sources={s: dict(url=v.SOURCES[s][1], sha256=v.SOURCES[s][2]) for s in sources})
        (folder/f"{panel}_audit.json").write_text(json.dumps(audit))
        write(folder/f"{panel}_split.csv", ["split", "row", "label", "rgb_sha256"],
              (dict(split=v.HALVES[j//(10*m)], row=j, label=j//m%10, rgb_sha256=f"{j:064x}")
               for j in range(20*m)))
        hashes = dict(ids_hash=v.digest(ids[:20*m].astype("i4")), values_hash=v.digest(values[:20*m]))
        for layer in v.LAYERS:
            base = f"{panel}_{layer}"
            key = dict(panel=panel, token=token, layer=layer)
            details = dict(key, delta_norm=0, bias_sd=0, effective_sd=0, norm_mean=0, norm_sd=0,
                           x_hash="0"*64, max_norm_error=0,
                           max_affine_error=0 if token=="cls" and not i and layer==5 else None)
            (folder/f"{base}_details.json").write_text(json.dumps(details))
            stats, rows = [], []
            for d, a in sorted(v.BANKS):
                seed = -1 if d < 0 else (20480300 + (token=="patch")*100000 + layer*1000 + i*100 + d)
                bank = dict(key, draw=d, seed=seed, arm=a)
                stats.append(dict(dict.fromkeys(v.STATS, 0), **bank, **hashes))
                for mode in v.MODES:
                    for target in range(10):
                        r = dict(dict.fromkeys(v.SCORES, 0), **bank, metric=mode, target=target)
                        for h in v.HALVES:
                            r[h+"_ties"] = 10*m
                            r[h+"_tie_slots"] = m
                            r[h+"_fractional_tp"] = m/10
                        rows.append(r)
            write(folder/f"{base}_scores.csv", v.SCORES, rows)
            write(folder/f"{base}_banks.csv", v.STATS, stats)


if __name__ == "__main__":
    unittest.main()
