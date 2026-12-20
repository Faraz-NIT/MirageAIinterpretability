"""Rebuild the GitHub overview from the recorded results and the paper's figures."""
import csv
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
NAVY, WHITE, MUTED = "#0D2033", "#F5FAFC", "#B6CCD9"
MINT, GOLD = "#68E7C4", "#FFB26D"


def banner():
    with (ROOT / 'analysis' / 'portability.csv').open() as source:
        precision = {r['measure']: 10 + 90 * float(r['mean'])
                     for r in csv.DictReader(source) if r['bank'] == 'rotated'}
    fig = plt.figure(figsize=(12, 3.8), facecolor=NAVY)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(380, 0))
    ax.axis("off")

    def label(x, y, s, size, color=WHITE, family="DejaVu Sans", weight="normal", ha="left"):
        ax.text(x, y, s, fontsize=size * .72, color=color, fontfamily=family,
                fontweight=weight, va="center", ha=ha)

    # Decorative contours below the title, outside the data panel.
    x = np.arange(600)
    for i in range(32):
        y = (307 + 3.2*i + 20*np.sin((x - 3*i)/87)
             - 41*np.exp(-((x - 150 - i*3)/77)**2)
             + 16*np.sin(x/50 + i*.12) + .0007*(x - 235)**2)
        ax.plot(x, y, lw=.74, color=MINT, alpha=.19 + (31-i)/145)
    ax.plot([49, 78], [52, 52], color=MINT, lw=2.2)
    label(92, 52, "VISION   /   INTERPRETABILITY", 17, MINT, "DejaVu Sans Mono", "bold")
    label(45, 122, "Mirages in", 59, family="DejaVu Serif")
    label(45, 192, "the Machine", 59, family="DejaVu Serif")
    ax.plot([526, 526], [42, 338], color="#345266", lw=.9)
    label(569, 53, "Mean retrieval precision", 23, weight="bold")
    label(569, 85, "Rotated controls  /  24 settings", 18, MUTED)

    def ypos(m):
        return 121 + (35 - m)*8.5

    y0 = ypos(precision["dd"])
    label(570, y0-9, f"{precision['dd']:.1f}%", 33, weight="bold")
    label(570, y0+25, "Original", 18, MUTED)
    for metric, color, marker, desc in (("cc", MINT, "o", "Search again"),
                                         ("dc", GOLD, "s", "Keep feature")):
        y = ypos(precision[metric])
        ax.plot([717, 945], [y0, y], color=color, lw=2.4)
        ax.plot(945, y, marker, color=color, ms=9)
        label(975, y-5, f"{precision[metric]:.1f}%", 33, color, weight="bold")
        label(975, y+28, desc, 18)
    ax.plot(717, y0, "o", color=WHITE, ms=9)
    fig.savefig(OUT / 'overview.png', dpi=200, facecolor=NAVY)
    plt.close(fig)


def gate_example():
    # One unit per image is retained in this constructed teaching example.
    fig = plt.figure(figsize=(12, 3.45), facecolor='#F5F8FA')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(345, 0))
    ax.axis('off')
    teal, copper, grey = '#007469', '#A54F12', '#4D6473'

    def write(x, y, s, size=20, color=NAVY, weight='normal', ha='left'):
        ax.text(x, y, s, fontsize=size*.72, color=color, fontweight=weight, ha=ha, va='center')

    write(35, 40, 'Which feature wins each image?', 25, weight='bold')
    for x, name, color in [(739, 'Feature A', teal), (956, 'Feature B', copper)]:
        ax.plot([x, x+23], [40, 40], color=color, lw=6)
        write(x+39, 40, name, color=color, weight='bold')
    ax.plot([35, 1165], [75, 75], color='#CDDAE1')
    ax.plot([602, 602], [106, 305], color='#CDDAE1')
    for off, shift, caption in [(0, 0, 'Before the shift'), (593, 2, 'After adding 2 to A on both images')]:
        write(off+35, 114, caption, 22, weight='bold')
        for idx, (a, b) in enumerate([(7, 8), (5, 4)]):
            y=184+idx*87
            write(off+35, y, f'Image {idx+1}', 19, grey)
            for k, (v, color) in enumerate([(a+shift, teal), (b, copper)]):
                yy = y-14+28*k
                ax.plot([off+140, off+140+v*27], [yy, yy], lw=10,
                        color=color, solid_capstyle='butt')
                write(off+151+v*27, yy, str(v), 18, color, 'bold')
            win, shade = ('A', teal) if a+shift>b else ('B', copper)
            write(off+459, y, win+' wins', 20, shade, 'bold')
    fig.savefig(OUT/'gate.png', dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    banner()
    gate_example()
    for name in ('freeze', 'parts'):
        subprocess.run(['pdftocairo', '-png', '-singlefile', '-scale-to', '1900',
                        str(ROOT / 'paper' / 'figures' / (name+'.pdf')),
                        str(OUT/name)], check=True)
