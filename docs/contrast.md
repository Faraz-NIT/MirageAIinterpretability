# Held-out contrast

Call `summaries, details = contrast(raw, codes, winners, y)` from `contrast.py`.
Use the same held-out image order throughout and the same feature basis in both arms.
Pass the rows from `score_revision.score(...)[0]` for each arm, including sparse
rows. Build the projection columns with

```python
units = sorted({r["feature"] for arm in ("discovery", "checkpoint")
                for r in winners[arm] if r["metric"] in ("j", "fixed")})
```

Supply finite centered projections before either intercept or gating, shape
`(n, len(units))`. The caller controls column alignment. Each arm of `codes`
contains held-out `(ids, values)` of shape `(n, 64)`, with distinct valid integer
IDs per image and nonnegative floating values. Labels are balanced integers.
The name `discovery` denotes origin A even when evaluating held-out images.
Origin B is `checkpoint`. Only the winner columns are expanded.

## Reading the output

For each metric and target, `a` and `b` are feature IDs. Average `replaced`
across the desired rows for the replacement fraction. `score_a` and `score_b`
are the two actual own-origin scores, checked against each winner's `test`
within absolute tolerance 1e-12. The change `delta` is B minus A.
`replacement` averages the effect of swapping a for b within each arm.
`rate` averages the change in reference score across arms for each winner.
`residual` averages the corresponding change in actual minus reference.
The three signed terms sum to the change. `cancellation` is the smaller of
total positive and absolute negative contributions, up to rounding.

Four rows per summary give the evaluating `arm` and selecting `origin` in
AA, AB, BA, BB order. Shared features appear twice per arm. `positives` is r,
`positive_tp` counts target firings, and `budget` is r for j or m for fixed.
`actual` and `reference` are J scores, with `gap` their difference.
Unprefixed counts describe the actual assignment and `raw_` fields describe
the reference. `above` and `ties` count images strictly above and at the cutoff,
with target counts `above_tp` and `tied_tp`. Binary actual uses a strict zero
threshold. A raw selection of zero has a null cutoff and no cutoff group.

The reference first selects `raw_k` highest projections. At either cutoff each
tied image receives `tie_weight = tie_slots / ties` (zero for an empty group).
For fixed retrieval with r below m, the raw assignment then adds
`raw_fill_weight = (m-r)/(n-r)` times each image's remaining inclusion capacity.
This averages uniform filling over tied selections. Actual fixed retrieval
handles zero ties directly. Final `tp` and `fp` include all fractional weights.
No labels enter ranking. J equals TP/m minus FP/(n-m).

`tv` is half the L1 distance in image units. Equal assignment mass implies
the total positive weight difference equals TV, so the absolute TP change
is at most TV and the FP change is its negative. Thus `bound` is
TV times (1/m + 1/(n-m)). Half the sum of all four bounds gives
`residual_bound` by the triangle inequality. These descriptive comparisons
do not establish causes or construct a joint top-64 code.

## CPU check

Run from this directory with NumPy installed.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B test_contrast.py
```

The test uses synthetic scores, an independent sorted tie-group calculation,
and shuffled sparse IDs. Timing excludes scoring and projection generation.
The timed fixture has 5,000 images and 19 unique winners. Real draws may
have up to 40. All implementation and test decisions were AI-assisted.
