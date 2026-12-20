"""Generate manuscript figures from run_panel and run_contrast CSV files.

python revision_plots.py --results results --out paper/figures
"""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle
from matplotlib.ticker import MaxNLocator
import numpy as np

PANELS = {"cifar10": "CIFAR-10", "eurosat": "EuroSAT", "stl10": "STL-10"}
TOKENS = ("cls", "patch")
BLOCKS = (2, 5, 8, 11)
METRICS = ("j", "fixed", "sparse")
TERMS = ("replacement", "rate", "residual", "delta")
NAVY, TEAL, AMBER = "#142F4B", "#00766F", "#AD5500"
GRAY, LIGHT, GRID = "#475F70", "#F0F5F7", "#D5DFE5"
COLORS = (NAVY, TEAL, AMBER, NAVY)
MARKS = ("o", "s", "^", "D")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "pdf.fonttype": 42, "text.color": NAVY,
                     "mathtext.fontset": "dejavusans", "axes.unicode_minus": True})


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def example(path):
    # Coordinates are typographic points. Each row has total inclusion mass two.
    fig = plt.figure(figsize=(6.5, 1.5))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 468), ylim=(108, 0))
    ax.axis("off")

    def label(x, y, s, color=NAVY, bold=False, align="center", size=8):
        ax.text(x, y, s, ha=align, va="center", color=color, fontsize=size,
                weight="bold" if bold else "normal")

    def box(x, y, w, h, fill, edge="none"):
        ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h,
                     boxstyle="round,pad=0,rounding_size=2",
                     facecolor=fill, edgecolor=edge, linewidth=.8))

    def icon(x, color, copies=1):
        for i in reversed(range(copies)):
            box(x+i*3, 26-i*1.6, 16, 12, "white", color)
        ax.add_patch(Polygon([(x-6, 30), (x-1, 24), (x+2, 27),
                              (x+4, 25), (x+7, 30)], color=color, lw=0))
        ax.add_patch(Circle((x-4, 23.5), 1.3, color=color))

    label(3, 7, "Constructed example", TEAL, True, "left", 9)
    label(465, 7, "Same winner  /  20 images  /  2 retrieval slots", NAVY, True, "right", 9)
    label(3, 26, "Raw rank", bold=True, align="left")
    xs = [158, 223, 288, 365]
    for x, name, color, n in zip(xs, ["1  Target", "2  Other", "3  Target", "4–20  Others"],
                                  [TEAL, GRAY, TEAL, GRAY], [1, 1, 1, 3]):
        icon(x, color, n)
        label(x, 40, name, color, True)
    label(444, 40, "Fixed J", bold=True)
    ax.axhline(47, color=GRID, lw=.8)
    rows = [("A", "Both rules", ["1", "1/19", "1/19", "1/19 each"], "9/19"),
            ("B", "Raw reference", ["1", "1", "0", "0"], "4/9"),
            ("B", "TopK", ["1", "0", "1", "0"], "1")]
    for y, (centre, rule, weights, score) in zip([57, 78, 97], rows):
        label(8, y, centre, bold=True)
        label(22, y, rule, align="left")
        for i, (x, w) in enumerate(zip(xs, weights)):
            if w == "1":
                box(x, y, 46, 15, TEAL if i in (0, 2) else NAVY)
            elif w != "0":
                box(x, y, 61 if i == 3 else 46, 15, "#E4F3F0")
            label(x, y, w, "white" if w == "1" else GRAY if w == "0" else NAVY, w == "1")
        label(444, y, score, bold=True, size=9)
    ax.axhline(67.5, color=GRID, lw=.7)
    save(fig, path)


def records(paths):
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as src:
            for row in csv.DictReader(src):
                draw = int(row["draw"])
                if draw < 0:
                    continue
                cell = row["panel"], row["token"], int(row["layer"])
                if cell[0] not in PANELS or cell[1] not in TOKENS or cell[2] not in BLOCKS:
                    raise ValueError(f"Unknown cell {cell} in {path}")
                yield (*cell, draw, int(row["seed"])), row


def insert(table, key, values):
    if key in table:
        raise ValueError(f"Duplicate observation {key}")
    v = np.asarray(values, dtype=float)
    if not np.isfinite(v).all():
        raise ValueError(f"Nonfinite observation {key}")
    table[key] = v


def read_effects(root):
    # Bank rows already contain the ten-class mean of 'hard' for each metric.
    banks = sorted(root.rglob("*_banks.csv"))
    pairs = defaultdict(dict)
    targets = defaultdict(dict)
    for key, row in records(banks or sorted(root.rglob("*_scores.csv"))):
        arm = row["arm"]
        if arm not in ("checkpoint", "discovery"):
            continue
        if banks:
            insert(pairs[key], arm, [row[m] for m in METRICS])
        else:
            insert(targets[key, arm], (row["metric"], int(row["target"])), row["hard"])
    for (key, arm), scores in targets.items():
        labels = sorted({t for m, t in scores})
        if len(labels) != 10 or len(scores) != 30:
            raise ValueError(f"Incomplete scores for {key} {arm}")
        insert(pairs[key], arm, [np.mean([scores[m, t] for t in labels]) for m in METRICS])
    if not pairs:
        raise FileNotFoundError(f"No rotated *_banks.csv or *_scores.csv observations under {root}")
    deltas = {}
    for key, arms in pairs.items():
        if len(arms) != 2:
            raise ValueError(f"Unpaired bank {key}")
        deltas[key] = arms["checkpoint"] - arms["discovery"]
    return deltas


def read_parts(root, effects):
    targets = defaultdict(dict)
    for key, row in records(sorted(root.rglob("*_contrast.csv"))):
        if row["metric"] != "fixed":
            continue
        insert(targets[key], int(row["target"]), [row[t] for t in TERMS])
    out = {}
    for key, group in targets.items():
        if len(group) != 10:
            warnings.warn(f"Incomplete contrast for {key}, omitting draw")
            continue
        values = np.stack(list(group.values()))
        if not np.allclose(values[:, :3].sum(axis=1), values[:, 3], atol=1e-10, rtol=0):
            raise ValueError(f"Terms do not sum to fixed J change for {key}")
        mean = values.mean(axis=0)
        if key not in effects or not np.isclose(mean[3], effects[key][1], atol=1e-10, rtol=0):
            raise ValueError(f"Contrast and panel disagree for {key}")
        out[key] = mean
    return out


def by_cell(data):
    groups = defaultdict(dict)
    for (panel, token, block, draw, seed), value in data.items():
        insert(groups[panel, token, block], draw, value)
    return {k: np.mean(list(v.values()), axis=0) for k, v in groups.items()}


def scale(values):
    lo, hi = min(0., values.min()), max(0., values.max())
    margin = (hi-lo or .01) * .12
    limits = lo-margin, hi+margin
    ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(*limits)
    ticks = [v for v in ticks if limits[0] < v < limits[1]]
    labels = ["0" if v == 0 else f"{v:+.2g}".replace("-", "−") for v in ticks]
    return limits, ticks, labels


def panel_axes(fig, titles, rows, group, values, left, bottom, top, gap):
    # Use hundredths of J for short, readable tick labels on narrow panels.
    limits, ticks, labels = scale(values * 100)
    limits = tuple(x / 100 for x in limits)
    ticks = [x / 100 for x in ticks]
    width = (.969-left-gap*(len(titles)-1))/len(titles)
    # Keep zero and thin crowded ticks identically across all panels.
    chosen = []
    for j in sorted(range(len(ticks)), key=lambda k: abs(ticks[k])):
        pos = (ticks[j]-limits[0])/(limits[1]-limits[0]) * width * 468
        half = 2.6*len(labels[j])
        if pos + half > width*468 + 13:
            continue
        if all(abs(pos-x) > half+h+3 for x, h, _ in chosen):
            chosen.append((pos, half, j))
    indices = [j for _, _, j in sorted(chosen)]
    ticks, labels = [ticks[j] for j in indices], [labels[j] for j in indices]
    axes = []
    for i, title in enumerate(titles):
        ax = fig.add_axes([left+i*(width+gap), bottom, width, top-bottom])
        ax.set(xlim=limits, ylim=(len(rows)-.5, -.5), yticks=[])
        ax.set_xticks(ticks, labels)
        ax.tick_params(length=0, labelsize=7.5, colors=GRAY, pad=4)
        ax.set_title(title, fontsize=9, weight="bold", color=NAVY, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for j, name in enumerate(rows):
            if (j//group) % 2 == 0:
                ax.axhspan(j-.5, j+.5, color=LIGHT, lw=0, zorder=-3)
            if i == 0:
                ax.text(-.06, j, name, transform=ax.get_yaxis_transform(),
                        va="center", ha="right", fontsize=8)
        for v in ticks:
            ax.axvline(v, color=GRAY if v == 0 else GRID,
                       lw=1 if v == 0 else .5, zorder=-1)
        axes.append(ax)
    return axes


def effects_plot(data, path):
    means = by_cell(data)
    fig = plt.figure(figsize=(6.5, 3))
    rows = [(t, b) for t in TOKENS for b in BLOCKS]
    names = [f"{'CLS' if t == 'cls' else 'Patch'}  {b:2d}" for t, b in rows]
    axes = panel_axes(fig, list(PANELS.values()), names, 4,
                      np.stack(list(means.values())), .118, .17, .785, .047)
    for ax, panel in zip(axes, PANELS):
        for y, (token, block) in enumerate(rows):
            values = means.get((panel, token, block))
            if values is None:
                ax.text(.5, y, "n/a", transform=ax.get_yaxis_transform(), ha="center", va="center")
                continue
            for i, v in enumerate(values):
                ax.plot(v, y+(i-1)*.265, MARKS[i], ms=4.5, color=COLORS[i],
                        mec="white", mew=.45)
    handles = [plt.Line2D([], [], marker=m, color=c, ls="", ms=5)
               for m, c in zip(MARKS[:3], COLORS)]
    fig.legend(handles, ["Binary J", "Fixed J", "Strict sparse J"], loc="upper center",
               ncol=3, frameon=False, handlelength=1, handletextpad=.45, fontsize=8.5)
    fig.text(.55, .023, "Mean held-out J change × 100  (checkpoint − discovery)", ha="center")
    save(fig, path)


def parts_plot(data, effects, path):
    # Require the same draws as in the main panel and all four blocks per row.
    cells = by_cell(data)
    incomplete = {key[:3] for key in effects.keys() - data.keys()}
    rows = [(p, t) for p in PANELS for t in TOKENS]
    means = {}
    for row in rows:
        keys = [(*row, b) for b in BLOCKS]
        if all(k in cells and k not in incomplete for k in keys):
            means[row] = np.mean([cells[k] for k in keys], axis=0)
    fig = plt.figure(figsize=(6.5, 2.4))
    if len(means) != len(rows):
        warnings.warn("Missing contrast data. Incomplete dataset/token groups are unavailable.")
    if not means:
        fig.text(.5, .5, "Fixed J breakdown unavailable", ha="center", va="center", color=GRAY)
        save(fig, path)
        return
    names = [f"{PANELS[p]}   {'CLS' if t == 'cls' else 'Patch'}" for p, t in rows]
    axes = panel_axes(fig, ["Replacement U", "Rate F", "Residual G", "Total ΔJ"],
                      names, 2, np.stack(list(means.values())), .18, .205, .86, .041)
    for i, ax in enumerate(axes):
        for y, row in enumerate(rows):
            if row not in means:
                ax.text(.5, y, "n/a", transform=ax.get_yaxis_transform(), ha="center", va="center")
                continue
            v = means[row][i]
            ax.plot([0, v], [y, y], color=COLORS[i], lw=1.6)
            ax.plot(v, y, MARKS[i], color=COLORS[i], ms=5, mec="white", mew=.5)
    fig.text(.57, .025, "Mean contribution to fixed J × 100  (checkpoint − discovery)", ha="center")
    save(fig, path)


def compare_search(root, output):
    cells=defaultdict(lambda: defaultdict(list))
    for f in sorted(root.glob('switch*/*_detail.csv')):
        for row in csv.DictReader(open(f)):
            if row['metric']!='fixed':continue
            bank='Rotated' if int(row['draw'])>=0 else 'Fitted'
            key=bank,row['panel'],row['token'],int(row['layer'])
            cells[key][row['origin'][0]+row['arm'][0]].append(float(row['actual']))
    fig,axes=plt.subplots(2,3,figsize=(6.55,3.54))
    fig.subplots_adjust(left=.091,right=.995,top=.843,bottom=.14,wspace=.115,hspace=.12)
    for row,bank in enumerate(['Rotated','Fitted']):
        for col,(panel,title) in enumerate(PANELS.items()):
            ax=axes[row,col]
            for t,token in enumerate(TOKENS):
                for i,l in enumerate(BLOCKS):
                    values=cells[(bank,panel,token,l)]
                    assert all(len(values[k])==(10 if row else 190) for k in ('dd','dc','cc'))
                    keep,search=[90*(np.mean(values[k])-np.mean(values['dd'])) for k in ('dc','cc')]
                    x=i+5*t
                    ax.plot((x,x),(keep,search),color='#93A8B1',lw=1.2,zorder=1)
                    ax.scatter(x+.09,search,c=TEAL,s=17,marker='o',edgecolors='none',zorder=3)
                    ax.scatter(x-.09,keep,c=AMBER,s=15,marker='s',edgecolors='none',zorder=3)
            ax.axhline(0,color=NAVY,lw=.8,zorder=2)
            if not row: ax.set_title(title,fontsize=9,pad=3,fontweight='bold',color=NAVY)
            ax.set_xticks([0,1,2,3,5,6,7,8], list(BLOCKS)*2 if row else ['']*8)
            ax.set_xlim(-.65,8.65)
            ax.set_yticks([-20,-10,0,10] if row else [-40,-20,0,20])
            ax.set_ylim((-27,12) if row else (-46,23))
            assert ax.get_ylim()[0] < min(min(v.get_ydata()) for v in ax.lines) and ax.get_ylim()[1] > max(max(v.get_ydata()) for v in ax.lines)
            if col:ax.tick_params(labelleft=False)
            ax.grid(axis='y',color=GRID,lw=.5)
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=3,labelsize=7.6,colors=NAVY)
            if row:
                for x,s in [(1.5,'CLS'),(6.5,'Patch')]:
                    ax.text(x,-.34,s,transform=ax.get_xaxis_transform(),ha='center',color=GRAY,fontweight='bold',fontsize=8)
        axes[row,0].set_ylabel(bank+' (pp)',color=NAVY,fontsize=8,fontweight='bold')
    handles=[plt.Line2D([0],[0],color=c,marker=m,ls='none',ms=5) for c,m in [(TEAL,'o'),(AMBER,'s')]]
    fig.legend(handles,['Search again at the checkpoint centre','Keep the feature chosen at the discovery mean'],loc='upper center',ncol=2,frameon=False,handlelength=1,handletextpad=.45,columnspacing=2,borderaxespad=.15,fontsize=8)
    save(fig,output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    compare_search(args.results,args.out / "freeze.pdf")
    example(args.out / "example.pdf")
    effects = read_effects(args.results)
    effects_plot(effects, args.out / "effects.pdf")
    parts_plot(read_parts(args.results, effects), effects, args.out / "parts.pdf")


if __name__ == "__main__":
    main()
