# Mirages in the Machine — vision world

A single bright glyph occupies one cell of a dark 4 by 4 grid. The grid has no visible lines. The task is to predict six properties of the image. Every combination occurs once. Held-out combinations test recombination of familiar values under the same rendering rules. The experiment cannot establish how features behave in natural images. In particular, a glyph always fits inside one transformer patch, and the model has separate row and column embeddings. These choices favor learning location.

## Run

```sh
python world.py --out results --device cpu --seeds 0 --epochs 70
```

The defaults are CPU, seeds 0 1 2 and 70 epochs. Use `--device cuda` for the GPU run. A one-epoch run checks execution only. With just NumPy, run `python world.py --out checks --render-only` to recreate the data and count tables. Run in a fresh process with a separate output directory for each configuration. Training also requires PyTorch. There are no downloads or pretrained weights.

## Rendering and partition

`make_world()` returns RGB uint8 images of shape (3072, 32, 32, 3), int64 labels of shape (3072, 6), int64 split codes of length 3072 and a list of names. Rows follow lexicographic product order with background changing fastest. Levels start at zero.

| Factor | Levels in order |
|---|---|
| shape | filled square, plus, diagonal cross, square frame |
| colour | #FF5B70, #FFD345, #33EEC7, #AA8EFF |
| size | bounding width 3, 5, 7 pixels |
| x | center column 3, 11, 19, 27 |
| y | center row 3, 11, 19, 27 |
| background | #121E3B, #331932, #0C312F, #332A18 |

Pixel coordinates start at the upper left and increase rightward and downward. Write a and b for the absolute coordinate offsets from the center. All glyphs lie inside max(a,b) ≤ r with r equal to size index plus one. The square fills this box. The plus uses min(a,b) = 0 for radii 1 and 2, and min(a,b) ≤ 1 for radius 3. The cross uses a = b and the frame uses max(a,b) = r. The largest glyph can touch the top or left edge. No pixel is clipped. Size measures extent and ink area varies with shape.

The split uses NumPy default_rng(1757).permutation(3072). The first 614 indices form discovery, the next 768 form test and the remainder form training. I selected the seed from integers 0 through 4999 by minimizing the largest relative deviation of a marginal count from split size divided by the number of levels, using labels alone. The maximum deviation was 7.492%. Across the full world each four-level class occurs 768 times and each size occurs 1024 times.

The local NumPy run confirmed 3072 distinct RGB arrays and checked all bounding boxes and ink counts. Each entry below counts unordered pairs in the same split differing in exactly the named factor. For each fixed tuple of the other five factors, a group of m images contributes m(m−1)/2. Direct pair enumeration reproduced these counts. Pairs can share images.

| Code and split | Images | shape | colour | size | x | y | background |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 train | 1690 | 1403 | 1411 | 923 | 1404 | 1397 | 1413 |
| 1 discovery | 614 | 189 | 182 | 131 | 193 | 180 | 171 |
| 2 test | 768 | 303 | 285 | 190 | 294 | 299 | 287 |

## Fixed training protocol

Each run resets the PyTorch seed before constructing a new model and uses a separate NumPy generator initialized with that run's seed for training permutations. The partition stays fixed. No SAE randomness enters this stage. All design decisions were AI-assisted.

Subtract 32 from each float32 RGB channel and divide by 128. Flatten 8 by 8 patches in row, column, channel order and project each 192-vector to 64 dimensions. Add learned row and column vectors and prepend a learned classification token. These three parameter arrays start as independent zero-mean Gaussian draws with standard deviation 0.08. Linear layers and LayerNorm use PyTorch defaults. Four pre-normalization blocks each apply residual self-attention with four heads of width 16 and scale 1/4, then a residual 64–128–64 GELU network. Final LayerNorm on the classification token yields the pooled vector X. Its learned affine parameters are included. One biased linear layer implements six independent slices of widths 4, 4, 3, 4, 4, 4.

Minimize the equally weighted mean of six cross-entropies. Each epoch shuffles only training rows without replacement and uses 13 batches of 128 and one of 26. AdamW uses betas (0.9, 0.999), epsilon 1e-8 and weight decay 0.02 on all parameters. For T total updates and H = round(0.08 T), update t starts at 1. Multiply 0.0015 by t/H through H, then by 0.05 + 0.475 [1 + cos(π(t−H)/(T−H))]. There is no augmentation, dropout, early stopping or checkpoint selection. The initial evaluation records X0. Only the final model supplies reported accuracies.

The CLI requests one thread for BLAS, OpenMP and both PyTorch thread pools, deterministic algorithms, cuBLAS workspace setting `:4096:8`, deterministic cuDNN without benchmarking and no TF32. Reproduction across different library versions or hardware may differ. Training speed, accuracy and numerical verification remain unmeasured here because PyTorch was unavailable.

## Evidence and reuse

- `world.csv`, `labels.csv`, `counts.csv` and `twins.csv` record uniqueness, row assignments, marginal counts, pairs and the number of images having at least one twin. `images.npy` follows the same row order.
- `runs.csv` records settings and versions. Per seed, `history_{seed}.csv` reports online training loss and correct counts before each batch update, aggregated by epoch. `accuracy_{seed}.csv` and `predictions_{seed}.csv` record final counts, rates and row predictions.
- `world_{seed}.npz` contains y, split, Unicode names, float32 X0 and X of shape (3072, 64), float32 W of shape (64, 23), float32 b of length 23 and six test fractions in acc. Load with allow_pickle=False. Split X @ W + b at columns 4, 8, 11, 15 and 19 and take each slice's argmax. The script compares all reconstructed logits to direct outputs with absolute tolerance 2e-5 and relative tolerance 1e-5, requiring identical predictions. `verification_{seed}.csv` records the maximum error and mismatch count.
- `weights_{seed}.npz` stores the complete final model state. To restore, call `model = build_model()` and then `model.load_state_dict({k: torch.from_numpy(v) for k, v in archive.items()})` with the loaded weights archive. Use the patch preprocessing in `train` and call `model.eval()` before inference.
