# Mirages in the Machine — signed glyph contrasts

This exploratory analysis asks how strongly a selected feature responds to a target change beyond its average response to the other five changes. All decisions were AI-assisted. The earlier share could equal one after an arbitrarily small isolated response. Here, reducing that response while keeping the rest of the bank fixed generally shrinks its contribution. Rare responses can still win. The statistic measures differential sensitivity in this factorial world and does not establish a feature's meaning or causal role in classification.

## Reproduction

Run in a fresh CPU process from the original repository root with NumPy and the supplied `search.py` and `compare.py` importable.

```sh
python newglyph.py --results results --out results/newglyph
```

The program searches beneath the results directory for one folder containing all five `world_SEED.npz` files and one containing all 50 `codes_SEED_METHOD_RUN.npz` files. Ambiguous complete sets raise an error. It checks factor order, lexicographic rows, split indices and sparse codes. It uses X, vision seeds 2 through 6, and archived learned and untrained runs 0 through 4 in original feature order. There is no refitting. The CPU generator in search.py sets one BLAS thread before NumPy loads and processes two banks at once.

For each seed subtract the training mean of X from the discovery and test rows. As in search.simulate, draw each bank with NumPy default_rng seeded by [735921, seed, 0, phase, i]. Phase 0 uses calibration indices 0 through 198 and phase 1 uses independent evaluation indices 0 through 199. Draw a float32 standard normal array of shape (512, 64), normalize rows to Euclidean length one and project the centered float32 inputs on those directions. Keep the 16 largest projections per scene using NumPy argpartition, rectify them and zero the rest. The single-column analysis uses column zero of this same competition. Streams match the archived X design. Backend arithmetic and boundary ties can differ from GPU results.

## Estimand and selection

Within each of discovery and test, enumerate every unordered pair agreeing on the five other labels once, including nonadjacent levels. For feature j and intervention k, D is the mean absolute activation difference over these pairs. A missing pair set is an input error. In each bank or archived run compute

\[
r=\sqrt{\frac{\sum_{a\in\mathrm{disc}}\sum_{j=0}^{511} h_{aj}^2}
{512\,n_{\mathrm{disc}}}},\qquad
S^p_{jk}=\frac{D^p_{jk}-\frac15\sum_{\ell\ne k}D^p_{j\ell}}{r}.
\]

The same discovery RMS includes every zero and applies to both widths, every target and both splits p. An entirely zero discovery matrix makes this primary statistic undefined and stops the run. There is no feature eligibility test, minimum activity, smoothing or clipping. Primary arithmetic after code generation uses float64. Binary sensitivity repeats selection and evaluation with indicators of strictly positive codes and divisor one. To preserve binary ties, for pair counts n and discordant counts c use L equal to the least common multiple of the six n values within a split. Set each w to c times (L divided by n). Rank by the integer 6w_k minus the sum of all w and divide by 5L for the signed score.

For each target separately maximize discovery score over column zero alone or columns 0 through 511. The first index wins a tie. Silent and constant columns compete with score zero and may beat negative scores. Freeze the index and evaluate it on test, retaining all signed values. Targets can share winners. The RMS score is invariant to common positive rescaling and still depends on how activation energy is distributed across features. The binary score measures changes in firing status and ignores magnitude.

## Calibration and reporting

Within each seed, mode, width and target, sort the 199 calibration held-out scores ascending. A beat requires a strictly positive held-out score strictly exceeding entry 190, counting from one. Equality fails. The secondary single_rate uses the same positive rule with the width-one cutoff even for full search. Its difference from the matched rate describes the effect of changing the benchmark.

* `scores.csv.gz` has 49,080 rows. Methods cal and gaussian identify calibration and fresh evaluation banks. Run and winner indices start at zero. Each row gives the discovery fire count, counts by target level (the fourth entry for size is padding zero), divisor, signed discovery and held-out scores, matched beat flag (blank for calibration), and six unscaled D values per split in shape, colour, size, x, y, background order.
* `pairs.csv` records split and twin sizes and scene counts by level. `cutoffs.csv` gives each matched threshold.
* `seed_levels.csv` averages over all runs per target. Macro averages weight the six targets equally. The n and beats columns count run-target observations and matched beats. Heldout is the signed mean, rate is the matched beat fraction, fires is mean discovery winner fire count, silent is its zero-count fraction, and negative and positive describe held-out signs.
* `summary.csv` gives absolute levels and within-seed contrasts as means and sample SDs (divisor four) over five equally weighted vision seeds. `seed_differences.csv` gives the underlying paired differences. Subtract the named comparator after averaging within seed. Width comparisons reuse banks, and learned and untrained share restart IDs. Gaussian comparisons pair by vision seed only.

The calibration describes individual banks under the specified generator. Evaluation banks share cutoffs. A learned or untrained beat is descriptive, with no assumed exchangeability or calibration of restart averages. Shared scenes, twins, targets and repeated fits do not provide additional independent vision seeds. The SD describes seed variation conditional on this world. No simultaneous error control or generalization to other worlds is claimed.
