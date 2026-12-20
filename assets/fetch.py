"""Reproduce the exact dSprites, Prisma SAE and OpenCLIP visual weights, no login."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import time
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
SPRITES = "https://raw.githubusercontent.com/google-deepmind/dsprites-dataset/fa310c66517cfc1939d77fe17c725154efc97127/dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"
SAE = "https://huggingface.co/Prisma-Multimodal/sae-top_k-64-cls_only-layer_5-hook_resid_post/resolve/cf8840b023929b709d6c7238b7cdefe97511e967/"
CLIP = "https://huggingface.co/laion/CLIP-ViT-B-32-DataComp.XL-s13B-b90K/resolve/f0e2ffa09cbadab3db6a261ec1ec56407ce42912/"
CLIP_FILE = CLIP + "open_clip_model.safetensors"
FILES = {
    "dsprites.npz": (SPRITES, "857dc001287e8efa226e0025fac6b29e5745c621b380b0d3363e4e33f4e28fa2"),
    "config.json": (SAE + "config.json", "656c6a4cfd6536d864fcfaa97b65eb1686f51b6a2d898b436f1ccf01aae8a747"),
    "open_clip_config.json": (CLIP + "open_clip_config.json", "d5654ca30b7766b77197fe1d7c118150eeb7ede68e18a9eb92824984f5392d22"),
    "weights.pt": (SAE + "weights.pt", "7f8a8cc94034e55882f0269886590e2b5b1cfe49c904a1b82cfbc395d7f8b5cf"),
    "visual.safetensors": (CLIP_FILE, "497577ec903b5970fad74bcd54a916748d9b1c593dee2493d8f68b8b29b141d9"),
}
HEADER_BYTES, VISION_START, TOTAL = 34032, 253746420, 605143284
HEADER_DIGEST = "02bdbe5f47a6ae586ab6bb1357df449fe388d0ab9b13ac5258a9da43520352fb"

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()

def visual_header(header):
    """Retain the contiguous visual.* part and shift its offsets back to zero."""
    if hashlib.sha256(header).hexdigest() != HEADER_DIGEST:
        raise ValueError("Unexpected safetensors header")
    entries = json.loads(header[8:])
    vision = {key: value for key, value in entries.items() if key.startswith("visual.")}
    for info in vision.values():
        info["data_offsets"] = [p - VISION_START + HEADER_BYTES for p in info["data_offsets"]]
    buf = json.dumps(vision, separators=(",", ":"), sort_keys=True).encode()
    buf += b" " * (-len(buf) % 8)
    return struct.pack("<Q", len(buf)) + buf

def _read(url, start=None, end=None):
    req = Request(url, headers={"User-Agent": "Mirages-replication/1.0"})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urlopen(req, timeout=120) as response:
        if start is not None and response.status == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                raise ValueError("Unexpected range")
        elif start:
            # Some servers ignore Range. Skip the text tensors without saving them.
            remaining = start
            while remaining:
                chunk = response.read(min(remaining, 2**20))
                if not chunk:
                    raise EOFError("Incomplete checkpoint")
                remaining -= len(chunk)
        n = None if start is None else end - start + 1
        while n is None or n:
            chunk = response.read(2**20 if n is None else min(n, 2**20))
            if not chunk:
                if n:
                    raise EOFError("Incomplete checkpoint")
                break
            yield chunk
            if n is not None:
                n -= len(chunk)

def fetch(asset_dir=HERE, names=None):
    directory = Path(asset_dir)
    directory.mkdir(exist_ok=True, parents=True)
    for name in (names or FILES):
        path = directory / name
        url, digest = FILES[name]
        if path.exists():
            if sha256(path) != digest:
                raise ValueError(f"{path} hash mismatch. Check or move this file and retry.")
            print("verified", name, flush=True)
            continue
        for attempt in range(3):
            try:
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
                    temp = Path(f.name)
                    if name == "visual.safetensors":
                        header = b"".join(_read(url, 0, HEADER_BYTES-1))
                        f.write(visual_header(header))
                        stream = _read(url+"?download=true", VISION_START, TOTAL-1)
                    else:
                        stream = _read(url)
                    for chunk in stream:
                        f.write(chunk)
                if sha256(temp) != digest:
                    raise ValueError(f"{name} download hash mismatch")
                temp.replace(path)
                print("downloaded and verified", name, flush=True)
                break
            except Exception:
                if "temp" in locals():
                    temp.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(2**attempt)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--only", choices=FILES, nargs="+")
    args = p.parse_args()
    fetch(args.out, args.only)
