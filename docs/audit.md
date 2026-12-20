# Mirages in the Machine

Can individual sparse features predict a class, respond selectively to its factor, support the classifier's decision and recur across fits? The audit requires all four for the same feature. The unit of replication for model comparisons is a vision training seed. The images and their partition are shared, so the results describe this factorial world and training procedure. All protocol and implementation decisions were AI-assisted.

## Run

Use a fresh output directory per invocation with NumPy, SciPy and PyTorch installed. The full command reads seven world archives.

```sh
python audit.py --world worlds --out audit_full --device cuda --seeds 0 1 2 3 4 5 6 --runs 5 --epochs 20
```

A short CPU check using all methods and both calibration seeds follows.

```sh
python audit.py --world worlds --out audit_check --device cpu --seeds 0 1 2 --runs 2 --epochs 1
```

The optional method list accepts learned, frozen_decoder, frozen_encoder and untrained. Subsets are for diagnostics. A missing control or a calibration seed with no eligible features in a control leaves thresholds undefined. One run leaves SAE stability undefined. Missing thresholds give blank feature flags and omit affected pass tables or rows, including the conjunction. No evaluation seed substitutes for a calibration seed. Only the full design gives the planned estimates.

## Fits and reference measurements

Subtract the train column means from X and divide every coordinate by the same root mean square of all centered train entries, s. Apply the same rule independently to X0 for a random vision encoder baseline. The SAE receives normalized X only. The encoder projects onto 512 directions with additive trainable encoder biases initialized to zero. Keep the 16 largest preactivations and rectify, allowing fewer than 16 positive codes. Reconstruct as hD with unit decoder rows and no intercept.

Run r draws a 512 by 64 standard Gaussian matrix with a CPU PyTorch generator seeded at 17001 + 100 times the vision seed + r and normalizes its rows. The decoder and encoder transpose start as independent copies of this matrix. Share draws across methods within a vision seed. Use different draws for each vision seed. The same generator supplies a fresh train permutation each epoch. Optimize mean squared entry error with Adam at 0.003, default betas 0.9 and 0.999, epsilon 1e-8, no weight decay, batch size 128 including the final partial batch. Renormalize updated decoder rows after every step. Learned updates both sides, frozen_decoder updates encoder and bias, frozen_encoder updates decoder alone. Untrained retains the starting map with zero updates. All fitted methods get identical batches and step counts. Floating point and tied top-k order can vary by device. With fixed encoders the codes and probe results should agree exactly with untrained, even when decoder effects differ.

On test, L0 counts positive codes per image on average. Explained variance is one minus summed squared reconstruction error divided by summed squared distance from the test coordinate means. A negative value is possible. For the probe, each of 23 one-vs-rest classes independently chooses the eligible feature maximizing absolute discovery AUROC distance from 0.5 and flips its sign if below 0.5. Ties use the first index. Evaluate that choice on test with half credit for tied pairs. Report the unweighted class mean A and chance-adjusted 2A − 1. An empty candidate set gives constant predictions and A = 0.5. Raw X and X0 use all discovery-varying coordinates. Candidate counts differ across representations.

## Feature tests

Eligibility requires at least five positive discovery activations and nonconstant discovery codes. Every eligible feature binds once to the class maximizing its positive-direction discovery AUROC, breaking ties in world factor order then class order. This direction tests evidence from activation. The bidirectional probe above answers a separate question. Keep all eligible features even if silent on test. Ineligible rows retain diagnostic scores and never pass.

1. **Discrimination** is test AUROC for the bound class.
2. **Twin selectivity** uses every unordered test pair differing in exactly one factor. For each factor average the absolute code change over its pairs. Divide the bound factor's mean by the sum of the six means, assigning zero when all vanish. This measures relative selectivity and can be large for tiny changes.
3. **Specific margin support** uses every test image with the bound class, including errors and zero activations. Head f's margin is the true logit minus its largest incorrect logit. Starting with the original logits XW + b, subtract s h_j D_j W, retaining the reconstruction residual. Recompute the competitor after subtraction. For each head take the original margin minus the intervened margin. From the bound head's signed mean subtract the largest among the five other heads' mean absolute changes, then floor at zero. Harmful changes reduce support. This tests the actual linear readout under a potentially off-manifold edit. Logit units depend on the trained heads.
4. **Stability** uses a maximum-total signed cosine Hungarian assignment of all unit decoder rows for every pair of runs within method and vision seed. Take each row's median matched cosine over the other four runs. Including dead rows gives a common assignment size. Matching measures direction alone and imposes one-to-one correspondence even if features split.

For each metric pool eligible features across runs and vision seeds 0 and 1 within each control separately. Use the largest of the three NumPy linear-interpolated 95th percentiles. Pass only if strictly greater, including at ties. The same eligibility and binding rule applies throughout. Evaluate seeds 2 through 6 separately without changing cutoffs. Control features share data and may capture genuine structure. These empirical benchmarks give no formal false-positive guarantee.

Report conditional pass fractions, passing slots divided by dictionary width, and distinct bound classes with a pass divided by 23 for each test and their conjunction. Empty eligible sets yield undefined conditional fractions and zero slot yield and coverage. Average runs equally within seed, then average evaluation seeds equally, dropping undefined values with counts shown. Seed SD is descriptive. Counts sum over runs and need not reproduce the equal-run mean by pooling.

A separate synthetic oracle uses concatenated one-hot labels as codes and logits, identity decoder and identity readout in unit scale. Identical repeated maps imply stability one by construction. The other three ideal scores are also one when the split contains the required classes and twins. Its pass fraction checks sensitivity to this explicit signal at unit margin, including any strict cutoff at or above one. It provides no estimate of power for real learned features. Its repeated seed rows represent the same control.

## Evidence map

- config.csv records invocation settings and versions. pairs.csv gives split and unordered twin counts.
- runs.csv and seed_metrics.csv give fit and probe measurements. probes.csv gives individual class choices and baselines.csv summarizes X and X0.
- features.csv gives zero-based feature IDs, binding, counts, component scores and pass flags. calibration.csv and thresholds.csv give control quantiles and cutoffs.
- passes.csv and seed_passes.csv give run and seed results. comparisons.csv subtracts each control from learned within seed. summary.csv uses evaluation seeds only.
- Each codes_SEED_METHOD_RUN.npz stores all image predictions as sparse triples. Reconstruct with `H = np.zeros(z["shape"], dtype=z["value"].dtype)` then `H[z["image"], z["feature"]] = z["value"]`. Row order follows the world. Columns of the AUROC matrices follow concatenated heads. Subtract the factor's starting offset from bound to get its local class. Scores follow the numbered order above. Matched IDs and cosines index the other run first and current feature second. Self entries are −1 and NaN. Train centering and scale describe X only. Gallery archives additionally provide dense H, labels and split for seed 2 run 0 per method. Join image indices to make_world() for rendering.
