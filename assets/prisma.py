"""Small inference-only implementation for one pinned OpenCLIP / Prisma CLS pair."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from safetensors import safe_open


class Prisma:
    """CLS of OpenCLIP ViT-B/32 DataComp after block 5 and Prisma's 64-active SAE."""

    def __init__(self, asset_dir="assets", device="cpu"):
        self.device = torch.device(device)
        path = Path(asset_dir)
        state = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        for key, shape in {"W_enc": (768, 49152), "W_dec": (49152, 768),
                           "b_dec": (768,), "b_enc": (49152,)}.items():
            if tuple(state[key].shape) != shape:
                raise ValueError(f"Unexpected Prisma parameter {key} shape")
            setattr(self, key, state[key].to(self.device))
        self.w = {}
        with safe_open(str(path / "visual.safetensors"), framework="pt", device="cpu") as f:
            for name in f.keys():
                if name.startswith("visual.transformer.") and int(name.split(".")[3]) > 5:
                    continue
                self.w[name.removeprefix("visual.")] = f.get_tensor(name).to(self.device)
        self.mean = torch.tensor([.48145466, .4578275, .40821073], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([.26862954, .26130258, .27577711], device=self.device).view(1, 3, 1, 1)

    def preprocess(self, images):
        """[N,H,W] or [N,1|3,H,W], binary or fractional [0,1], with square inputs."""
        x = torch.as_tensor(images)
        if x.ndim == 3:
            x = x[:, None]
        if x.ndim != 4 or x.shape[1] not in (1, 3) or x.shape[2] != x.shape[3]:
            raise ValueError("Expected square images of shape [N,H,W] or [N,1|3,H,W]")
        x = x.detach().to(device="cpu", dtype=torch.float32)
        if not (x.amin() >= 0 and x.amax() <= 1):
            raise ValueError("Input must be finite values in [0,1]")
        x = x.mul(255).round().byte().permute(0, 2, 3, 1).contiguous().numpy()
        # PIL as used by Prisma. A shortest-edge resize and center crop coincide for squares.
        resized = np.stack([
            np.asarray(Image.fromarray(a[..., 0] if a.shape[-1] == 1 else a)
                .resize((224, 224), Image.Resampling.BICUBIC).convert("RGB"))
            for a in x
        ])
        z = torch.from_numpy(resized).permute(0, 3, 1, 2).to(self.device, torch.float32) / 255
        return (z - self.mean) / self.std

    @torch.no_grad()
    def cls(self, images):
        """Return [N,768] post-residual CLS after six blocks, before final LayerNorm."""
        w = self.w

        def norm(z, prefix):
            return F.layer_norm(z, (768,), w[prefix+".weight"], w[prefix+".bias"], 1e-5)

        def project(z, prefix):
            return F.linear(z, w[prefix+".weight"], w[prefix+".bias"])

        z = F.conv2d(self.preprocess(images), w["conv1.weight"], stride=32)
        n = len(z)
        z = torch.cat((w["class_embedding"].expand(n, 1, -1), z.flatten(2).transpose(1, 2)), dim=1)
        z = norm(z + w["positional_embedding"], "ln_pre")
        for idx in range(6):
            p = f"transformer.resblocks.{idx}."
            qkv = F.linear(norm(z, p+"ln_1"), w[p+"attn.in_proj_weight"], w[p+"attn.in_proj_bias"])
            q, k, v = qkv.reshape(n, 50, 3, 12, 64).permute(2, 0, 3, 1, 4)
            attended = F.scaled_dot_product_attention(q, k, v)
            z = z + project(attended.transpose(1, 2).reshape(n, 50, 768), p+"attn.out_proj")
            z = z + project(F.gelu(project(norm(z, p+"ln_2"), p+"mlp.c_fc")), p+"mlp.c_proj")
        return z[:, 0].contiguous()

    def encode(self, x):
        """Compute dense [N,49152] codes with at most 64 positive entries each."""
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        values, indices = torch.topk(pre, k=64, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, indices, values.relu())

    def decode(self, h):
        return h @ self.W_dec + self.b_dec
