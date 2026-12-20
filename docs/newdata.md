# Evaluation panels

The source files come from pinned Hugging Face mirrors. The names “train”, “validation” and “test” on the source sites identify file partitions. This protocol takes the following training partitions as sources of discovery and held-out examples. No classifier, dictionary or backbone is trained by the loader. The discovery and test split here is internal to the experiment.

| Source | Available RGB images | Resolution | Discovery per class | Held out per class |
|---|---:|---:|---:|---:|
| [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10/tree/0b2714987fa478483af9968de7c934580d0bb9a2) | 50,000 | 32 × 32 | 500 | 500 |
| [EuroSAT RGB](https://huggingface.co/datasets/timm/eurosat-rgb/tree/b4e28552cd5f3932b6abc37eb20d3e84901ad728) | 16,200 | 64 × 64 | 500 | 500 |
| [STL-10](https://huggingface.co/datasets/tanganke/stl10/tree/49ae7f94508f7feae62baf836db284306eab0b0f) | 5,000 | 96 × 96 | 250 | 250 |

Each panel has ten classes. EuroSAT is RGB imagery of land cover. The STL-10 Parquet metadata stores numeric class labels. The class names come from the pinned dataset card. Use the actual run manifests to identify which panels were evaluated. This loader's audit establishes only sample identity, composition and pixel uniqueness.

## Sampling and identity

Check the byte size and SHA-256 of each file before reading any examples. Decode RGB images at source dimensions. Exclude all copies of any bitwise duplicate within each candidate pool. For CIFAR-10, also exclude images matching either of the 10,000-row CIFAR-10 and CIFAR-100 test files examined in the initial study. The host audit found one historical match in the 50,000 CIFAR-10 rows. Across the three candidate pools the within-source check found no exact duplicates. The other datasets differ in pixel dimensions from the historical CIFAR pools. Their historical-match counters are zero by construction.

For each panel use a separate NumPy PCG64 generator seeded with 723813. For labels in ascending numerical order, permute the eligible row IDs, initially sorted in ascending order. Take the first m for discovery and the next m for testing, where m is the per-class number in the table. Concatenate by partition then class, preserving the random order within each class. The function returns an unsigned byte array of shape [N, H, W, 3], the ordered labels and the original row IDs.

To recreate the manifests from a directory containing the module, install NumPy, Pillow and PyArrow, then run

```python
import newdata
for panel in ("cifar10", "eurosat", "stl10"):
    pixels, labels, ids = newdata.load(panel, "recreated")
    del pixels, labels, ids
```

Compare row ID hashes before comparing pixel hashes. JPEG decoder differences can alter RGB values on EuroSAT while leaving the source files identical. File hashes refer to compressed bytes. Each image digest uses the unresized RGB byte array in row-major order. The order hash uses concatenated little-endian 64-bit row IDs.

## Limits

The checks do not detect altered copies, near-duplicate scenes, geographic neighbours, or inclusion in the models' training data. The EuroSAT comparison measures performance across sampled images from a common pool, without a geographic holdout. Sharing a random split across models makes contrasts paired. Repeated random dictionaries do not increase the number of independent images or trained models.
