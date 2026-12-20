"""Balanced, deterministic image panels. Row IDs refer to pinned Parquet files.

Both halves use held-out rows of public datasets' training partitions. These are
fresh for the proposed evaluation, with no claim about pretraining exposure.
No labels are needed from either CIFAR test source to check pixel identity.
"""
from pathlib import Path
import collections
import csv
import hashlib
import io
import json
import time
import urllib.request

import numpy as np
from PIL import Image

SEED = 723813
C10 = "uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/"
C100 = "uoft-cs/cifar100/resolve/aadb3af77e9048adbea6b47c21a81e47dd092ae5/cifar100/"
EURO = "timm/eurosat-rgb/resolve/b4e28552cd5f3932b6abc37eb20d3e84901ad728/data/"
STL = "tanganke/stl10/resolve/49ae7f94508f7feae62baf836db284306eab0b0f/data/"
BASE = "https://huggingface.co/datasets/"
TEST = "test-00000-of-00001.parquet"
TRAIN = "train-00000-of-00001.parquet"
# URL suffix, file length, SHA-256, rows, side, image column
SOURCES = {
    "cifar10": (C10 + TRAIN, 119705255, "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883", 50000, 32, "img"),
    "cifar10_old": (C10 + TEST, 23940850, "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de", 10000, 32, "img"),
    "cifar100_old": (C100 + TEST, 23772751, "98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68", 10000, 32, "img"),
    "eurosat": (EURO + TRAIN, 55255643, "ae8a233b3d5ffd2c8197ebe1f6841b3ff10e44c25300af9c34bb6c3bf20b40cb", 16200, 64, "image"),
    "stl10": (STL + TRAIN, 88950094, "b450f19e41454731be0bcddc7093fcf9793fe9b64ea795e6ef18ca77f34c353d", 5000, 96, "image"),
}
PER_HALF = {"cifar10": 500, "eurosat": 500, "stl10": 250}
CLASSES = {
    "cifar10": "airplane automobile bird cat deer dog frog horse ship truck".split(),
    "eurosat": "AnnualCrop Forest HerbaceousVegetation Highway Industrial Pasture PermanentCrop Residential River SeaLake".split(),
    "stl10": "airplane bird car cat deer dog horse monkey ship truck".split(),
}


def _download(key, f):
    url, size, sha, *_ = SOURCES[key]
    for attempt in range(3):
        try:
            f.seek(0)
            f.truncate()
            h = hashlib.sha256()
            with urllib.request.urlopen(BASE + url, timeout=180) as src:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    if f.tell() + len(chunk) > size:
                        raise ValueError(f"Oversize response for {key}")
                    f.write(chunk)
                    h.update(chunk)
            if f.tell() != size or h.hexdigest() != sha:
                raise OSError(f"Unexpected digest or incomplete response for {key}")
            f.seek(0)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def _records(key, f):
    import pyarrow.parquet as pq
    _, _, _, n, side, column = SOURCES[key]
    table = pq.ParquetFile(f)
    if table.metadata.num_rows != n:
        raise ValueError("Unexpected number of images")
    use_labels = key in PER_HALF
    cols = [column]
    if use_labels:
        cols.append("label")
        names = json.loads(table.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
        expected = [str(i) for i in range(10)] if key == "stl10" else CLASSES[key]
        # STL10 Parquet uses numeric names. Its pinned dataset card gives the semantic labels.
        if names != expected:
            raise ValueError(f"Wrong label order in {key}: {names}")
    rid = 0
    for batch in table.iter_batches(256, columns=cols, use_threads=False):
        for row in batch.to_pylist():
            with Image.open(io.BytesIO(row[column]["bytes"])) as img:
                if img.size != (side, side) or img.mode != "RGB":
                    raise ValueError(f"Unexpected {key} image format: {img.size}, {img.mode}")
                pixels = np.asarray(img)
                yield rid, row.get("label"), pixels
                rid += 1
    if rid != n:
        raise ValueError("Truncated input")


def load(name="cifar10", out=None):
    """Return uint8 NHWC RGB images, int64 labels and original int64 row IDs.

    First half discovery, second half test, each ordered by class. Remove every
    copy of duplicate RGB images before selection, including exact pixel matches
    to either CIFAR test set for 32-pixel inputs. No perceptual matching.
    """
    m = PER_HALF[name]
    _, _, _, n, side, _ = SOURCES[name]
    excluded = set()
    prior = ["cifar10_old", "cifar100_old"] if name == "cifar10" else []
    for key in prior:
        with io.BytesIO() as f:
            _download(key, f)
            for _, _, pix in _records(key, f):
                excluded.add(hashlib.sha256(pix).digest())
    with io.BytesIO() as f:
        _download(name, f)
        y = np.empty(n, dtype=np.int64)
        hashes = []
        for rid, label, pix in _records(name, f):
            y[rid] = label
            hashes.append(hashlib.sha256(pix).digest())
        counts = collections.Counter(hashes)
        unique = np.array([counts[h] == 1 for h in hashes])
        old = np.array([h in excluded for h in hashes])
        keep = unique & ~old
        if not np.array_equal(np.unique(y), np.arange(10)):
            raise ValueError("Unexpected classes")
        rng = np.random.Generator(np.random.PCG64(SEED))
        eligible = [np.flatnonzero(keep & (y == i)) for i in range(10)]
        if min(map(len, eligible)) < 2*m:
            raise ValueError(f"Too few distinct images for {name}: {list(map(len, eligible))}")
        picked = np.stack([rng.permutation(idx)[:2*m] for idx in eligible])
        ids = np.concatenate([picked[:, :m].ravel(), picked[:, m:].ravel()])
        index = {rid: i for i, rid in enumerate(ids)}
        pixels = np.empty((len(ids), side, side, 3), dtype=np.uint8)
        f.seek(0)
        for rid, _, pix in _records(name, f):
            if rid in index:
                pixels[index[rid]] = pix
    if len(set(hashes[i] for i in ids)) != len(ids) or set(hashes[i] for i in ids) & excluded:
        raise ValueError("Unexpected overlap")
    if any(hashlib.sha256(x).digest() != hashes[i] for i, x in zip(ids, pixels)):
        raise ValueError("Pixel order changed")
    if not np.array_equal(y[ids], np.tile(np.repeat(np.arange(10), m), 2)):
        raise ValueError("Unbalanced split")
    if out is not None:
        out = Path(out)
        out.mkdir(exist_ok=True, parents=True)
        with (out / (name + "_split.csv")).open("w", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(["split", "row", "label", "rgb_sha256"])
            for i, rid in enumerate(ids):
                w.writerow(["discovery" if i < 10*m else "test", rid, y[rid], hashes[rid].hex()])
        audit = dict(dataset=name, seed=SEED, per_class_per_half=m, classes=CLASSES[name],
                     sources={key: dict(url=BASE + SOURCES[key][0], sha256=SOURCES[key][2])
                              for key in prior + [name]}, source_rows=n,
                     duplicate_rows=int((~unique).sum()), historical_matches=int(old.sum()),
                     eligible_by_class=list(map(len, eligible)), kept=len(ids),
                     row_id_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                     rgb_sha256=hashlib.sha256(pixels).hexdigest())
        (out / (name + "_audit.json")).write_text(json.dumps(audit, indent=2) + "\n")
    return pixels, y[ids], ids
