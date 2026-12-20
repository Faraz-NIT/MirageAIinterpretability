# Prisma checkpoint inventory and conventions

The manifest pins eight public sparse autoencoders in two training families on [OpenCLIP ViT-B/32 DataComp.XL-s13B-b90K](https://huggingface.co/laion/CLIP-ViT-B-32-DataComp.XL-s13B-b90K/tree/f0e2ffa09cbadab3db6a261ec1ec56407ce42912). All use ImageNet-1K, 768 inputs, 49,152 features, 64 active slots and float32 parameters. The block index is zero-based. The hook is the residual stream after the MLP residual addition, before the next block or final LayerNorm. The cards and live configuration fields agree on each hook. Cached activation paths can be stale and caching is disabled.

## Selection

For each block we used the unique Prisma-Multimodal repository named `sae-top_k-64-cls_only-layer_L-hook_resid_post` and the lexicographically first repository matching `imagenet-sae-top_k-64-patches_only-layer_L-hook_resid_post-64-NN` among those listed at selection. The final numeric suffix reflects upstream reconstruction performance, so this rule can favour lower upstream scores. We used no downstream measurements for this choice. The patch training hyperparameters vary across layers. Treat differences by layer and token type as descriptive. These checkpoints share a backbone and do not supply eight independent vision-model replicates.

| Index | Input | Revision and repository | Configured learning rate |
|---:|---|---|---:|
| 2 | CLS | [sae-top_k-64-cls_only-layer_2-hook_resid_post](https://huggingface.co/Prisma-Multimodal/sae-top_k-64-cls_only-layer_2-hook_resid_post/tree/4ca1d7079f312b15cd374b73761ffcf12eef8148) | 0.0002 |
| 5 | CLS | [sae-top_k-64-cls_only-layer_5-hook_resid_post](https://huggingface.co/Prisma-Multimodal/sae-top_k-64-cls_only-layer_5-hook_resid_post/tree/cf8840b023929b709d6c7238b7cdefe97511e967) | 0.0002 |
| 8 | CLS | [sae-top_k-64-cls_only-layer_8-hook_resid_post](https://huggingface.co/Prisma-Multimodal/sae-top_k-64-cls_only-layer_8-hook_resid_post/tree/44707538700459cd0949dd97ba3a7e9d28370e7c) | 0.0002 |
| 11 | CLS | [sae-top_k-64-cls_only-layer_11-hook_resid_post](https://huggingface.co/Prisma-Multimodal/sae-top_k-64-cls_only-layer_11-hook_resid_post/tree/73611b78df558947515c213b56be74c3b2be91f0) | 0.0002 |
| 2 | PATCH | [imagenet-sae-top_k-64-patches_only-layer_2-hook_resid_post-64-78](https://huggingface.co/Prisma-Multimodal/imagenet-sae-top_k-64-patches_only-layer_2-hook_resid_post-64-78/tree/f871a47c0b29bf6a98b713dc887d1780939692f5) | 0.000501705 |
| 5 | PATCH | [imagenet-sae-top_k-64-patches_only-layer_5-hook_resid_post-64-75](https://huggingface.co/Prisma-Multimodal/imagenet-sae-top_k-64-patches_only-layer_5-hook_resid_post-64-75/tree/20662cd2223f5555f021d22476e0883ce9694ad5) | 0.000130414 |
| 8 | PATCH | [imagenet-sae-top_k-64-patches_only-layer_8-hook_resid_post-64-79](https://huggingface.co/Prisma-Multimodal/imagenet-sae-top_k-64-patches_only-layer_8-hook_resid_post-64-79/tree/a09732f783b239991fe1ba51a45241724cbb98a4) | 0.000231347 |
| 11 | PATCH | [imagenet-sae-top_k-64-patches_only-layer_11-hook_resid_post-64-77](https://huggingface.co/Prisma-Multimodal/imagenet-sae-top_k-64-patches_only-layer_11-hook_resid_post-64-77/tree/bc5b696c2348dd7b770755c268011f65d1d7b015) | 0.000757244 |

## Encoding

On CLS, select token 0 and use its raw residual vector. On patches, omit CLS and apply the following normalization separately to each patch before estimating the mean or subtracting any centre. Standard deviation here uses PyTorch's default correction of one.

```python
z = x - x.mean(dim=-1, keepdim=True)
z = z / (z.std(dim=-1, keepdim=True) + 1e-5)
```

For the native encoder use `pre = (z - b_dec) @ W_enc + b_enc`, replacing `z` with `x` on CLS. Apply TopK across features per token and ReLU to the 64 retained entries. An image has 49 patch vectors in this backbone. The reference implementation is available for [patch selection](https://github.com/Prisma-Multimodal/ViT-Prisma/blob/28a94bb33428f196d95fe3342c9daf0b998685e9/src/vit_prisma/sae/training/activations_store.py#L259-L260), [normalization](https://github.com/Prisma-Multimodal/ViT-Prisma/blob/0e6bf52c16d2645a8259cd8f2e870f1b578c812b/src/vit_prisma/sae/sae.py#L75-L95), [encoding](https://github.com/Prisma-Multimodal/ViT-Prisma/blob/0e6bf52c16d2645a8259cd8f2e870f1b578c812b/src/vit_prisma/sae/sae.py#L564-L585) and [TopK](https://github.com/Prisma-Multimodal/ViT-Prisma/blob/0e6bf52c16d2645a8259cd8f2e870f1b578c812b/src/vit_prisma/sae/sae.py#L789-L801). The exact upstream training commit is unspecified.

## Integrity and formats

The manifest records the Hugging Face model API's LFS SHA-256 for each `weights.pt` and a locally computed SHA-256 of each pinned `config.json`. Check the downloaded bytes against both hashes before loading. We validated file layout and tensor metadata by reading header byte ranges from all eight archives and testing restricted PyTorch loading with sparse placeholder storage. This check covers serialization and sizes only. It cannot establish numerical performance or validate full file hashes.

CLS archives contain the state dictionary directly. Patch archives contain `cfg` and `state_dict`. The loader maps the archived configuration type to an inert local class and uses `weights_only=True`. The verified shapes are `W_enc[768,49152]`, `W_dec[49152,768]`, `b_enc[49152]` and `b_dec[768]`. The checkpoint cards do not specify a redistribution licence. Obtain the files directly from the pinned repositories.
