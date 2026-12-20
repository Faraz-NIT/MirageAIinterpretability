# Signed glyph contrast verification

The independent NumPy implementation in `verify_glyph.py` imports no code from the analysis. Run `python verify_glyph.py` from the repository root for a quick check. Use `python verify_glyph.py --full` for the complete replay. An external source directory containing `world/` and `audit/` can be supplied with `--archive DIR`.

The complete CPU replay passed. It reconstructed all 25 trained and 25 untrained code matrices from sparse archives and regenerated 995 calibration and 1,000 evaluation Gaussian banks from saved representations. The quick check replays all 50 archived fits and the first and last bank in each Gaussian stream for each vision seed. Both versions recompute the two contrasts from all 49,080 score rows and verify 120 cutoffs, exceedances, seed-level aggregates and across-seed level means and sample deviations. For replayed banks the check independently enumerates pairs, selects winners on discovery images, and recomputes their responses on held-out images. It covers both widths and both metrics. Binary searches use integer arithmetic to resolve ties.

## Full search over 512 columns

Counts require a positive test score strictly above the 190th ordered value among 199 calibration banks matched by seed, target, score and search width.

| Score | Learned | Untrained | Fresh Gaussian |
|---|---:|---:|---:|
| Bank RMS scaled contrast | 150/150 | 7/150 | 296/6,000 |
| Binary contrast | 148/150 | 10/150 | 284/6,000 |

The two scores selected the same learned column in 126 of 150 searches. Without a firing floor, learned winners fired on at least 78 of 614 discovery images for the RMS score and 64 for the binary score. Both medians were 146. Counting broad responses remains possible. Bank-wide scaling also leaves sensitivity to rescaling a single column.

The 150 searches span five vision seeds, five fits per seed and six targets. They share images and fitted models. The counts describe repeated searches, not independent trials. This AI-assisted check starts from archived features and codes. It does not rerun training, validate human interpretations, or establish transfer beyond the supervised glyph task.
