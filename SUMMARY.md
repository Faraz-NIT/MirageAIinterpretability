# Summarizing Mirages in the Machine

From the repository root run `python summarize.py --results results --out analysis`. Only Python and NumPy are needed. The script sets numerical thread limits before importing NumPy. Run `python -B test_summarize.py` for a temporary synthetic integration test.

The reader looks recursively under the results directory for the original runner suffixes `*_scores.csv`, `*_banks.csv`, `*_contrast.csv` and `*_detail.csv`. Keep one copy of each result. Identities come from CSV columns. Either or both switch directories may be absent. Hash rechecks and model artifacts are outside this endpoint comparison.

## Files written

- `summary.md` gives the primary rotated fixed-coverage comparison, overall held-out scores, paired contrasts, audit counts and exploratory decomposition when available.
- `coverage.csv` lists each planned token, panel and layer for each source. Complete means draw −1 and exactly 0 through 18. Auxiliary files are banks for main and details for switch. Missing and orphan counts refer to cell draws. Check coverage before interpreting any partial average.
- `main.csv` and `decomposition.csv` contain estimates for cells, overall, and marginal groups by panel, token and layer. Blank grouping fields are pooled. Filter by scope and bank before comparing rows. An empty source yields headers only.
- `reconciliation.csv` compares the two discovery-selected winners separately by token, panel, layer, draw, metric, target and arm. It compares recorded seeds, feature IDs and held-out test scores against a and score_a or b and score_b. Absolute score tolerance is 1e-12. Status names identify all failed checks or missing counterparts. When no switch data exist this table has headers only. Mismatches do not replace or filter results.

## Estimation

The script checks for ten consistent labels per cell within each source, all expected metrics and arms per draw, unique rows, paired seeds and distinct rotation seeds across cell draws within each source. A malformed partial draw fails instead of changing the class or arm weights. Missing whole draws and cells remain absent. Optional diagnostics use the available complete auxiliary groups only. A missing input directory produces an explicit no-data report.

Each class receives equal weight within a draw. Arm differences use the same draw and classes. Cells receive equal weight within each group. For C observed cells with nᵢ independent rotations and sample variance sᵢ² of the draw means or paired differences, the reported MC SE is √(Σᵢ sᵢ²/nᵢ) / C. It is blank for unrotated banks and when any contributing rotation count is below two. Draw numbers shared by different cells do not imply shared seeds. The SE excludes image sampling, model selection, training and between-cell uncertainty.

Direction counts use signs of cell means and separately of individual cell draws, with absolute values up to 1e-12 counted as zero. They are descriptive. The cell_draws column counts contributing cell draws, including one per cell for unrotated banks.

## Measures

In main.csv a blank minus field denotes an arm level. Otherwise subtract the named arm from arm. The script reports all six rotated pairs and checkpoint minus discovery for unrotated banks.

- Metrics j, fixed and sparse use their own discovery winners. discovery_score averages discovery. test_score averages hard, equal to test for j and fixed. Strict sparse scores are zero above the held-out cap. test_uncapped averages sparse test without changing winners.
- Each split's firing fraction averages positive counts divided by split size. Each split has ten classes with 250 images each for STL-10 and 500 otherwise. Dense means strictly more positives than one class size. dense_count counts such winners out of ten per draw and over_cap_fraction divides by ten. A feature winning multiple labels counts once per label. fixed zero_boundary_fraction counts the fraction of winners with cutoff zero, including any fractional fill from zeros.
- The bank metric uses discovery firing counts. effective_features is the inverse sum of squared firing shares and top_half_count is the smallest number of features covering at least half the firings. Both come directly from the bank file.

In decomposition.csv arm and minus identify the comparison throughout. score_a and score_b are endpoint levels under discovery and checkpoint respectively. replaced is the fraction of changed winner IDs. delta is score_b minus score_a. The signed replacement, rate and residual components sum to delta. Absolute values are taken per target before averaging. cancellation is half the sum of absolute components less half the absolute delta, floored at zero. cancelling_fraction counts cases above 1e-12. No ratios of signed components are used.

The detail measures tv, bound and abs_gap average all four origin and winner combinations per target, retaining duplicate winners. TV is half the L1 assignment difference in image units. The per-comparison score bound multiplies TV by 1/m + 1/(n−m), with m images per class and n per split. abs_gap measures the absolute actual minus reference score difference. The summary field residual_bound is half the sum of the four bounds, twice their mean. It remains available without detail files.

Implementation and reporting choices were AI-assisted. Synthetic checks do not establish empirical outcomes.
