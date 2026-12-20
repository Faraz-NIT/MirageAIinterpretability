# Mirages in the Machine
## How often does a random dictionary look selective after search?

For a fixed model, representation and target factor, measure the fraction of fresh random banks whose discovery winner beats the single-feature 95th percentile on held-out twins. Compare that fraction with the rate under a cutoff calibrated for the same search width. The difference measures how much the choice of benchmark changes apparent success. A fresh scene can preserve a random direction's sensitivity to a factor. Holding out scenes alone does not account for the number of directions inspected.

All design decisions were AI-assisted. This is a protocol and implementation, with no empirical model results reported here.

### Run

Run from the directory containing `search.py`. Each input archive is `world_SEED.npz` with the contracted lexicographic rows, labels, splits and representations. Output CSVs are replaced each invocation. Use separate output directories for different runs.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python search.py --world worlds --out results --device cuda --seeds 0 1 --cal 199 --eval 200
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python search.py --world worlds --out smoke --device cpu --seeds 0 --cal 3 --eval 4
```

CPU uses NumPy. CUDA batches 32 banks by default with torch float32 and TF32 matrix multiplication disabled. Use `--batch` to change memory use. CPU defaults to two banks. Tiny smoke runs cannot resolve a 5% rank decision.

### Frozen procedure

Use X and X0 separately. X0 is the same vision model before training. Subtract the corresponding training mean without further scaling. For bank i draw 512 independent 64-dimensional standard Gaussian rows and divide each by its Euclidean norm. NumPy `default_rng([735921, seed, rep, phase, i])` generates float32 draws in row order. Representation codes are 0 for X and 1 for X0. Phase codes are 0 for calibration and 1 for evaluation. Bank indices start at zero in each phase. These streams are separate from model fitting. IID row order supplies a random ordering.

For each scene retain the largest 16 projections across all 512 rows, clip negative values to zero and set other entries to zero. There is no bias or encoder fitting. Exact boundary ties use the backend's TopK or partition convention. Floating point reductions and ties can differ across devices. Prefixes always see the same competition. Both activity rules use these same TopK codes. The unrestricted comparison removes the discovery firing gate only.

Within discovery and test separately, group scenes by the five unchanged labels. Enumerate every unordered pair in each group once, including nonadjacent levels. Unique rows ensure a change in the remaining label. For split r, feature j and intervention k compute

\[
 D^r_{jk}=|T^r_k|^{-1}\sum_{(a,b)\in T^r_k}|h_{aj}-h_{bj}|,\qquad
 S^r_{jk}=D^r_{jk}/\sum_{l=1}^6 D^r_{jl}.
\]

Each factor receives equal weight before normalization. Empty pair sets are an input error. A zero denominator gives zero share and excludes the feature on discovery. The primary rule additionally requires strictly positive activation on at least 1% of discovery scenes, rounding the required count up. No test activity filter applies. A missing winner scores zero with index −1. A selected feature with zero total test change keeps its index and scores zero. Never replace a winner on test. Small absolute changes can still produce large shares.

```text
for each model and representation
    for each calibration or evaluation bank
        form full TopK codes once
        compute all discovery changes and shares
        for each activity rule, prefix M and prespecified target k
            restrict to eligible indices 0 through M−1
            choose highest discovery share for k, breaking ties by lowest index
            freeze index or mark missing
        gather frozen columns on test
        compute their six test changes and return each target share
    calibrate by rule, width and target using calibration banks alone
    count strict exceedances and rank decisions on fresh evaluation banks
```

### Calibration and audit

For each factor and rule, the M=1 distribution measures a marginal random column with failures included. The M=512 distribution measures a discovery search followed by a single held-out score. Neither maximizes over test features. Report both thresholds and the matched threshold for each M in 1, 8, 64, 512. The empirical 95th percentile is order statistic ceil(0.95 B) in ascending order, with B calibration banks. A violation is strictly above that value. Divide violations by all evaluation banks, including failures.

For a matched score t the split Monte Carlo rank is

\[
 p(t)=\frac{1+\sum_{b=1}^{B}\mathbf{1}[T_b\ge t]}{B+1}.
\]

With B=199, strict exceedance of observation 190 is equivalent to p ≤ 0.05. Ties count against rejection. For other B the two rules can differ. The finite-sample rank guarantee assumes exchangeability with the matched generator conditional on fixed representations and splits, averaging over calibration and a fresh draw. A particular fitted threshold can have a different conditional violation probability. Given calibration and fixed data, the 200 evaluation banks are independent trials per cell. Comparisons across widths and rules reuse banks and are paired. Twins share scenes. Neither twins nor columns are independent replicates.

The six searches have prespecified targets. Selecting the best factor, rule, width, SAE initialization or model afterward requires repeating that selection in the null procedure. No simultaneous error control, feature validity probability, or cross-model inference follows. The two-factor linear calculation in theory.md illustrates the mechanism. Six interventions, sparse competition and discovery selection preclude directly applying its independent maximum formula here.

### Files and trained-code comparison

* `search_pairs.csv` records split scene and twin counts, training count and discovery firing floor.
* `search_scores.csv` records every bank, winner, eligible count, discovery firing count and share, held-out share, six absolute test changes in factor order and matched evaluation p. Calibration p cells are blank.
* `search_summary.csv` gives one row per reference cutoff per evaluation cell. Compare `single`, `matched` and `full` using `q95`, `violations` and `rate`. Matched rank counts and rates repeat across reference rows. Missing counts refer to the reference calibration and current evaluation widths respectively. Flat selected counts exclude missing indices.
* `search_SEED_X.npz` and `search_SEED_X0.npz` store `cal` and `evaluation` with axes bank, rule, width, factor and corresponding label arrays. Rule order is floor01 then unrestricted. Factor order is shape, colour, size, x, y, background.

Supply the SAE's actual nonnegative codes in world row order with its original 512-column order and competition fixed. The following example assumes a trained SAE on X for model seed 0.

```python
import numpy as np
from search import search, rank_p

with np.load("worlds/world_0.npz", allow_pickle=False) as world:
    result = search(h, world["y"], world["split"])
with np.load("results/search_0_X.npz", allow_pickle=False) as null:
    p = rank_p(null["cal"], result["test"])
full_scores = result["test"][0, 3, :]
full_indices = result["index"][0, 3, :]
full_ranks = p[0, 3, :]
```

The function accepts NumPy or torch h of shape (3072, 512) and NumPy labels and splits. Returned NumPy arrays `index`, `fires`, `discovery` and `test` have shape (2, 4, 6). `changes` adds a final axis of six interventions. `eligible` has shape (2, 4). For five SAE initializations retain individual scores and average scores within vision seed for description. A single-bank rank does not calibrate that average. Trained SAE ranks describe standing against the specified simulator unless exchangeability is separately justified.
