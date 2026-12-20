# Independent validation for Mirages in the Machine

This stage tested the verifier on synthetic inputs only. No campaign outputs were available. All implementation and validation decisions were AI-assisted.

## Running the checks

From the repository root, run one command per fresh Python process. The verifier uses the standard library, NumPy and SciPy on CPU and sets BLAS and OpenMP thread counts to one before importing NumPy. It reads local results without modifying them.

```sh
python -B verify_revision.py
python -B verify_revision.py --results results --only revcls
python -B verify_revision.py --results results --only revpatch
python -B test_verify_revision.py
```

The first command checks both folders and compares their panels. Each single-folder command omits that comparison. A missing file, malformed record or failed check produces a nonzero exit status. A PASS line covers the named folder only. Use the exit status for the entire invocation.

## Checks on every cell

Each token family must contain CIFAR-10, EuroSAT and STL-10 at layers 2, 5, 8 and 11. Each cell has two original arms at draw −1 and four arms for each draw from 0 through 18. Discovery and checkpoint occur throughout. Random and effective occur only on rotated draws. The original seed field is −1. Rotated seeds must equal 20480300 + 100000 × patch indicator + 1000 × layer + 100 × panel index + draw, with panels indexed from zero in the order above. Each bank must have one observation for every combination of ten targets and three metrics. This gives 936 banks and 28,080 score rows per folder. Checks use keys and do not depend on score row order.

Panel checks cover pinned source URLs and SHA-256 metadata, label names, sample sizes, seed, feasible exclusion totals, ordered balanced halves, in-range distinct source rows and distinct RGB digests within each panel. Each half has 500 images per class for CIFAR-10 and EuroSAT and 250 for STL-10. The verifier hashes the ordered row IDs as little-endian 64-bit integers. Both token folders must agree on audit metadata and ordered split records. Cell checks cover identity, digest format, finite nonnegative diagnostics, where the affine error is recorded and agreement of checkpoint bias and norm summaries across panels.

For each half let m be the class size and n = 10m. Binary J equals TP/m − FP/(n−m). With fractional true positives F, fixed J equals F/m − (m−F)/(n−m). The verifier recovers the integer numerator F times the tie size and checks the corresponding fraction. Below m positive firings, all positive hits count and remaining slots are shared uniformly among zeros. Otherwise the cutoff must be positive. With s tied images and b available slots, the verifier checks that some integer allocation of target hits above, at and below the cutoff satisfies sF = s times hits above + b times hits tied, respecting group capacities. These counts need not identify a unique allocation.

The verifier checks both J values, the selected metric on each half, repeated feature records, class-total bounds and discovery ranking among reported candidates for each target. Sparse winners must have at most m discovery firings. Their hard score is zero if test firings exceed m. All other hard scores equal the selected test score. The three bank summaries are unweighted means of ten recomputed hard scores. Absolute tolerance for score and mean comparisons is 10⁻¹². Activity and concentration summaries undergo arithmetic and range checks, including consistency with selected feature counts. No effect size, sign, positive activity or difference between arms is required.

## Independent sparse replay

For CIFAR-10 layer 5, each folder must contain all six archives from draws −1 and 0. The verifier checks array keys, shapes, types, label order, distinct valid feature IDs per image and finite nonnegative descending values. It restores uint16 IDs to int32 before hashing and hashes float32 values in row-major order. Both digests must match the corresponding bank.

The replay uses no production scoring code. It builds one compressed sparse column matrix per half from strictly positive entries. Sparse multiplication by class indicators gives per-feature hit counts. For columns with at least m firings, partitioning finds the m-th largest value. Integer weights allocate full credit above the cutoff and fractional credit at it. Other columns use implicit zeros. No dense image-by-feature matrix is constructed.

All 49,152 discovery features compete for binary and fixed J. Sparse competition restricts binary J to eligible features. Binary ranking uses integer counts. Fixed ranking compares rational counts by integer cross-products. Equal scores retain the lowest ID. The same winners are evaluated on test with fresh test cutoffs. The replay compares winner IDs, counts, cutoff values, tie sizes, slots and fractional numerators exactly. These determine the scores checked above. It also recomputes discovery firing totals, active feature count, inverse squared firing-share sum, minimum number of features accounting for half the firings, largest share and the minimum and mean active slots across both halves.

## Limits and tests

For banks without archives, unreported candidates cannot be searched, and the original activations, tie membership and concentration statistics cannot be reconstructed. Hashes without corresponding bytes receive format or metadata consistency checks only. The verifier does not retrieve source files, pixels, weights or embeddings, repeat sampling, verify pixel exclusions, regenerate rotations or establish that a shared seed produced a shared matrix. Matching records establish recorded pairing only. Hash agreement cannot authenticate jointly altered records and arrays. The checks do not establish an empirical effect or evaluate downstream statistical claims.

The synthetic suite passed in this stage. It compares sparse replay with a small dense, fully sorted oracle using exact fractions, including silent features, equal winners, positive and zero ties and changes in test eligibility. It exercises a complete two-folder synthetic grid and checks rejection of an impossible tie allocation, altered seed, incorrect winner, wrong ID digest, wrong bank mean and incorrect sparse hard score. Temporary fixtures stay under the working directory and are removed after the test. PASS lines from this suite refer only to fixtures.
