"""Read the pinned Prisma checkpoints. First verify SHA-256 against manifest.json."""
import torch


class _ConfigData:
    """Inert data holder for the archived training configuration."""


def load_prisma(path, token, layer):
    """Return CPU state dict for one CLS or patch checkpoint."""
    if token == 'patch':
        name = 'vit_prisma.sae.config.VisionModelSAERunnerConfig'
        with torch.serialization.safe_globals([(_ConfigData, name)]):
            archive = torch.load(path, map_location='cpu', weights_only=True)
        cfg = archive['cfg']
        expected = dict(model_name='open-clip:laion/CLIP-ViT-B-32-DataComp.XL-s13B-b90K',
                        layer_subtype='hook_resid_post', hook_point_layer=layer,
                        d_in=768, d_sae=49152, use_patches_only=True,
                        cls_token_only=False, context_size=49, normalize_activations='layer_norm',
                        activation_fn_str='topk', activation_fn_kwargs={'k': 64})
        for k, v in expected.items():
            if getattr(cfg, k) != v:
                raise ValueError(f'Unexpected archived configuration {k}')
        state = archive['state_dict']
    elif token == 'cls':
        state = torch.load(path, map_location='cpu', weights_only=True)
    else:
        raise ValueError(token)
    for k, shape in dict(W_enc=(768,49152), W_dec=(49152,768),
                         b_dec=(768,), b_enc=(49152,)).items():
        if tuple(state[k].shape) != shape or state[k].dtype != torch.float32:
            raise ValueError(f'Unexpected state dict for {k}')
    return state
