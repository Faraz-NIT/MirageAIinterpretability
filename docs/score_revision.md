# Scorer fields

Keep both Python files together. Run `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B score_revision.py` for the synthetic checks. Only the tests use a seeded generator.

`score(ids, vals, y, width=49152)` takes discovery rows followed by equally many test rows. Each row must have distinct valid feature IDs. Both halves must have the same balanced classes with m examples each. Missing entries and explicit zeros count as zero.

## Rows

Each dictionary identifies a `metric` (`j`, `fixed`, or `sparse`), integer class `target`, and zero-based `feature` selected on discovery. Ties favor the lowest ID. `discovery` and `test` give the selected rule’s J on that feature. `hard` equals test J except that a sparse winner with more than m test positives gets zero. The winner stays unchanged.

Each prefix `discovery_` and `test_` supplies the following fields for every winner.

| Suffix | Meaning |
|---|---|
| positives | Images with activation above zero |
| tp, fp | Target and other images among positives |
| j | Binary TP/m − FP/(n−m), with n images per split |
| cutoff | Activation at rank m in descending order |
| ties, tie_slots | Images at cutoff and slots remaining after stronger images |
| fractional_tp | Target mass in the top m, weighting each cutoff image by tie_slots/ties |
| fixed | J using fractional_tp and FP equal to m − fractional_tp |

Sparse selection maximizes binary J among units with at most m discovery positives, including unused units. Fixed retrieval ranks each split independently without labels. Its test score is transductive.

## Discovery diagnostics

`total_firings` counts positive image-feature pairs. `active_features` counts features with any firing. For shares of total firings, `effective_features` is the reciprocal sum of squared shares, `top_share` is the largest share, and `top_half_count` is the fewest features accounting for at least half the firings. All diagnostics are zero when no feature fires.
