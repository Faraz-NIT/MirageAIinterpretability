"""Factorial pixel glyphs and a small supervised ViT. Rendering needs only NumPy."""
import argparse
import csv
import itertools
import math
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np

COUNTS = (4, 4, 3, 4, 4, 4)
NAMES = ("shape", "colour", "size", "x", "y", "background")
INK = np.array([[255, 91, 112], [255, 211, 69], [51, 238, 199], [170, 142, 255]], np.uint8)
PAPER = np.array([[18, 30, 59], [51, 25, 50], [12, 49, 47], [51, 42, 24]], np.uint8)
BATCH = 128


def make_world():
    y = np.array(list(itertools.product(*map(range, COUNTS))), dtype=np.int64)
    images = np.broadcast_to(PAPER[y[:, 5], None, None], (len(y), 32, 32, 3)).copy()
    a, b = np.abs(np.indices((7, 7)) - 3)
    for size, r in enumerate((1, 2, 3)):
        edge = np.maximum(a, b)
        masks = (edge <= r, np.minimum(a, b) <= (r == 3), a == b, edge == r)
        for shape, mask in enumerate(masks):
            dy, dx = np.where(mask & (edge <= r))
            rows = np.flatnonzero((y[:, 0] == shape) & (y[:, 2] == size))
            images[rows[:, None], 8*y[rows, 4, None]+dy, 8*y[rows, 3, None]+dx] = INK[y[rows, 1], None]
    order = np.random.default_rng(1757).permutation(len(y))
    split = np.zeros(len(y), dtype=np.int64)
    split[order[:614]] = 1
    split[order[614:1382]] = 2
    return images, y, split, list(NAMES)


def table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def check_world(out, images, y, split):
    unique = len(set(map(bytes, images)))
    assert unique == len(y) == 3072
    assert np.array_equal(np.ravel_multi_index(y.T, COUNTS), np.arange(len(y)))
    assert np.bincount(split).tolist() == [1690, 614, 768]
    rows, pairs = [], []
    for code in range(3):
        keep = split == code
        for j, (name, n) in enumerate(zip(NAMES, COUNTS)):
            freq = np.bincount(y[keep, j], minlength=n)
            target = keep.sum()/n
            assert np.max(abs(freq/target - 1)) < .08
            for k, count in enumerate(freq):
                rows.append((code, keep.sum(), name, k, count, target))
            group = keep.reshape(COUNTS).sum(axis=j)
            twins = (group*(group-1)//2).sum()
            assert twins > 80
            pairs.append((code, name, twins, group[group >= 2].sum()))
    table(out/"counts.csv", ["split", "n", "factor", "level", "count", "balanced_target"], rows)
    table(out/"twins.csv", ["split", "factor", "unordered_pairs", "images_with_twin"], pairs)
    table(out/"world.csv", ["images", "unique_images", "split_seed"], [(len(y), unique, 1757)])
    table(out/"labels.csv", ["index", "split", *NAMES], ((i, split[i], *v) for i, v in enumerate(y)))
    np.save(out/"images.npy", images)


def build_model():
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(64)
            self.qkv = nn.Linear(64, 192)
            self.proj = nn.Linear(64, 64)
            self.ff = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 128),
                                    nn.GELU(), nn.Linear(128, 64))

        def forward(self, z):
            batch, tokens, width = z.shape
            q, k, v = self.qkv(self.norm(z)).reshape(batch, tokens, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind()
            weights = ((q @ k.transpose(-2, -1)) * .25).softmax(-1)
            z = z + self.proj((weights @ v).transpose(1, 2).reshape(batch, tokens, width))
            return z + self.ff(z)

    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch = nn.Linear(192, 64)
            self.row = nn.Parameter(torch.randn(1, 4, 1, 64)*.08)
            self.col = nn.Parameter(torch.randn(1, 1, 4, 64)*.08)
            self.cls = nn.Parameter(torch.randn(1, 1, 64)*.08)
            self.blocks = nn.Sequential(*(Block() for _ in range(4)))
            self.norm = nn.LayerNorm(64)
            self.head = nn.Linear(64, sum(COUNTS))

        def forward(self, patches):
            z = self.patch(patches) + (self.row+self.col).flatten(1, 2)
            z = torch.cat((self.cls.expand(len(z), -1, -1), z), dim=1)
            x = self.norm(self.blocks(z)[:, 0])
            return x, self.head(x)

    return ViT()


def train(args, seed, images, y, split, names):
    import torch
    from torch.nn import functional as F
    torch.manual_seed(seed)
    model = build_model().to(args.device)
    patches = torch.from_numpy(images).reshape(-1, 4, 8, 4, 8, 3).transpose(2, 3).reshape(-1, 16, 192)
    patches = (patches.to(args.device, dtype=torch.float32)-32)/128
    labels = torch.from_numpy(y).to(args.device)
    idx = np.flatnonzero(split == 0)
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def encode():
        model.eval()
        xs, logits = zip(*(model(p) for p in patches.split(BATCH)))
        return torch.cat(xs).cpu().numpy(), torch.cat(logits).cpu().numpy()

    X0, _ = encode()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.02, foreach=True)
    steps = math.ceil(len(idx)/BATCH)*args.epochs
    warm = max(1, round(.08*steps))
    history = []
    step = 0
    for epoch in range(args.epochs):
        model.train()
        order = torch.from_numpy(rng.permutation(idx)).to(args.device)
        totals = torch.zeros(7, device=args.device)
        for ids in order.split(BATCH):
            step += 1
            progress = (step-warm)/(steps-warm)
            lr = .0015*(step/warm if step <= warm else .05+.95*(1+math.cos(math.pi*progress))/2)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            parts = model(patches[ids])[1].split(COUNTS, dim=1)
            targets = labels[ids].unbind(1)
            loss = sum(F.cross_entropy(p, t) for p, t in zip(parts, targets))/6
            loss.backward()
            opt.step()
            with torch.no_grad():
                totals[0] += loss*len(ids)
                totals[1:] += torch.stack([(p.argmax(1) == t).sum() for p, t in zip(parts, targets)])
        values = totals.cpu().tolist()
        history.append((seed, epoch+1, len(idx), lr, values[0]/len(idx), *map(int, values[1:])))
    out = args.out
    table(out/f"history_{seed}.csv", ["seed", "epoch", "n", "last_lr", "mean_loss",
                                      *["correct_"+s for s in names]], history)
    X, logits = encode()
    W = model.head.weight.detach().cpu().numpy().T.copy()
    b = model.head.bias.detach().cpu().numpy().copy()
    rebuilt = X @ W + b
    np.testing.assert_allclose(rebuilt, logits, rtol=1e-5, atol=2e-5)
    def predict(z):
        return np.stack([p.argmax(1) for p in np.split(z, np.cumsum(COUNTS)[:-1], axis=1)], 1)
    pred = predict(rebuilt)
    np.testing.assert_array_equal(pred, predict(logits))
    correct = pred == y
    acc = correct[split == 2].mean(0)
    metrics = []
    for code in range(3):
        subset = correct[split == code]
        for j, name in enumerate(names):
            metrics.append((seed, code, name, len(subset), subset[:, j].sum(), subset[:, j].mean()))
    table(out/f"accuracy_{seed}.csv", ["seed", "split", "factor", "n", "correct", "accuracy"], metrics)
    table(out/f"verification_{seed}.csv", ["seed", "n", "max_abs_logit_error", "prediction_mismatches"],
          [(seed, len(y), np.max(abs(rebuilt-logits)), (pred != predict(logits)).sum())])
    table(out/f"predictions_{seed}.csv", ["index", "split", *names],
          ((i, split[i], *v) for i, v in enumerate(pred)))
    np.savez(out/f"weights_{seed}.npz", **{k: v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    np.savez(out/f"world_{seed}.npz", y=y, split=split, names=np.array(names), X=X, X0=X0, W=W, b=b, acc=acc)
    print(seed, "test accuracy", acc, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and distinct nonnegative seeds")
    args.out.mkdir(parents=True, exist_ok=True)
    data = make_world()
    check_world(args.out, *data[:3])
    if args.render_only:
        return
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    table(args.out/"runs.csv", ["seed", "epochs", "batch", "device", "torch", "numpy", "cuda"],
          [(s, args.epochs, BATCH, args.device, torch.__version__, np.__version__, torch.version.cuda)
           for s in args.seeds])
    for seed in args.seeds:
        train(args, seed, *data)


if __name__ == "__main__":
    main()
