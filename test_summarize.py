"""Small synthetic integration test. Run with python test_summarize.py."""
import tempfile
from pathlib import Path
import csv
import summarize as s
import numpy as np


def save(path, rows):
    path.parent.mkdir(exist_ok=True)
    s.write_csv(path, list(rows[0]), rows)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_summary():
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        root = Path(tmp)
        out = root / "analysis"
        s.run(root, out)
        assert not read(out / "main.csv")
        switch, details = [], []
        for i, token in enumerate(("cls", "patch")):
            scores, banks = [], []
            for d in range(-1, 19):
                key = dict(token=token, panel="stl10", layer=2, draw=d, seed=100*i+d if d >= 0 else -1)
                x = (i+1)*d/100
                for arm in s.ARMS[:2] if d < 0 else s.ARMS:
                    banks.append(dict(**key, arm=arm, effective_features=42, top_half_count=7))
                    for metric in ("j", "fixed", "sparse"):
                        for t in range(10):
                            value = d/100 + (x if arm == "checkpoint" else 0)
                            scores.append(dict(**key, arm=arm, metric=metric, target=t, feature=1,
                                test=value, hard=0 if metric == "sparse" and t < 2 else value,
                                discovery=.1, discovery_positives=250, test_positives=251 if t < 2 else 249,
                                discovery_cutoff=1, test_cutoff=int(t < 2)))
                if not i:
                    for metric in ("j", "fixed"):
                        for t in range(10):
                            base = dict(**key, metric=metric, target=t, a=1, b=1)
                            switch.append(dict(**base, score_a=d/100, score_b=d/100+x, replaced=0,
                                delta=x, replacement=0, rate=x+.1, residual=-.1,
                                cancellation=max(0,(abs(x+.1)+.1-abs(x))/2), residual_bound=.2))
                            for a, b in s.product(s.ARMS[:2], repeat=2):
                                details.append(dict(**base, arm=a, origin=b, tv=22.5, bound=.1, gap=.05))
            save(root/token/"stl10_2_scores.csv", scores)
            save(root/token/"stl10_2_banks.csv", banks)
        s.run(root, out)
        assert not read(out/"reconciliation.csv")
        rows = read(out/"main.csv")

        def get(metric, measure, minus=""):
            return next(r for r in rows if r["scope"] == "overall" and r["bank"] == "rotated"
                        and r["arm"] == "checkpoint" and r["minus"] == minus
                        and r["metric"] == metric and r["measure"] == measure)

        r = get("fixed", "test_score", "discovery")
        np.testing.assert_allclose([float(r["mean"]), float(r["mc_se"])],
            [.135, np.std(np.arange(19)/100, ddof=1)*np.sqrt(5/19)/2])
        assert r["positive_cells"] == "2" and r["zero_draws"] == "2"
        for k, name, expected in [("sparse","test_score",.18), ("sparse","test_uncapped",.225),
                                  ("fixed","test_zero_boundary_fraction",.8),
                                  ("sparse","test_over_cap_fraction",.2), ("bank","top_half_count",7)]:
            np.testing.assert_allclose(float(get(k, name)["mean"]), expected)
        switch[0]["score_a"] += .001
        save(root/"switchcls"/"stl10_2_contrast.csv", switch)
        save(root/"switchcls"/"stl10_2_detail.csv", details)
        s.run(root, out)
        audit = read(out/"reconciliation.csv")
        assert sum(r["status"] == "score" for r in audit) == 1
        assert sum(r["status"] == "missing_switch" for r in audit) == 800
        decomp = read(out/"decomposition.csv")
        assert all(float(r["mean"]) == 22.5 for r in decomp if r["measure"] == "tv")
        assert any(r["measure"] == "tv" for r in decomp)
        assert all(not r["mc_se"] for r in decomp if r["bank"] == "unrotated")


if __name__ == "__main__":
    test_summary()
