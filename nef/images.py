"""Sentinel-2 image embeddings (S2-100K) from a frozen SSL4EO-S12 ResNet50 (MoCo).

Only used to pretrain the location encoder (pretrain.py); never part of the exported model.
Encoder and preprocessing follow torchgeo's ResNet50_Weights.SENTINEL2_ALL_MOCO:
13 Sentinel-2 bands, resize 256, center crop 224, divide by 10,000. S2-100K (L2A) has 12
bands without B10, so B10 is a zero band.
"""

import io
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tifffile
import torch
import torchvision
from torch import nn

S2_DIR = Path("/lustre/mlnvme/data/jhecht_hpc-nef/s2-100k")
# https://hf.co/torchgeo/resnet50_sentinel2_all_moco (sha256 prefix df8b932e)
WEIGHTS = Path("data/weights/resnet50_sentinel2_all_moco-df8b932e.pth")
B10 = 10  # index of the missing band in SSL4EO's 13-band order
PATCH_KM = 2.56  # 256 px at 10 m


def read_shards(s2_dir, shards):
    """Yield (patch_idx, uint16 array [256, 256, 12]) for the given shard numbers."""
    for s in shards:
        with tarfile.open(Path(s2_dir) / "data" / f"shard-{s:05d}.tar") as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(".tif"):
                    idx = int(Path(m.name).stem.split("_")[1])
                    yield idx, tifffile.imread(io.BytesIO(tf.extractfile(m).read()))


def ssl4eo_resnet50(weights=WEIGHTS):
    """Frozen ResNet50 with 13 input bands; returns 2048-d pooled features."""
    model = torchvision.models.resnet50()
    model.conv1 = nn.Conv2d(13, 64, 7, 2, 3, bias=False)
    model.fc = nn.Identity()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if not k.startswith("fc.")}
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def preprocess(batch):
    """[B, 256, 256, 12] uint16 -> [B, 13, 224, 224] float (center crop, /10,000, zero B10)."""
    x = torch.from_numpy(np.stack(batch).astype(np.float32)).permute(0, 3, 1, 2) / 10000
    x = torch.cat((x[:, :B10], torch.zeros_like(x[:, :1]), x[:, B10:]), 1)
    return x[..., 16:240, 16:240]


@torch.inference_mode()
def embed(shards, device, s2_dir=S2_DIR, batch_size=128):
    """{'patch_idx' [N], 'coords' [N, 2] lon/lat float32, 'emb' [N, 2048] float32}."""
    meta = pq.read_table(Path(s2_dir) / "metadata.parquet", columns=["patch_idx", "lon", "lat"]).to_pydict()
    lonlat = dict(zip(meta["patch_idx"], zip(meta["lon"], meta["lat"], strict=True), strict=True))
    model = ssl4eo_resnet50().to(device)
    idx, emb, buf = [], [], []

    def flush():
        emb.append(model(preprocess(buf).to(device)).float().cpu())
        buf.clear()

    for i, (k, arr) in enumerate(read_shards(s2_dir, shards)):
        if arr.shape != (256, 256, 12):
            raise ValueError(f"patch_{k}: unexpected shape {arr.shape}")
        idx.append(k)
        buf.append(arr)
        if len(buf) == batch_size:
            flush()
        if (i + 1) % 1000 == 0:
            print(f"  embedded {i + 1:,} images", flush=True)
    if buf:
        flush()
    return {
        "patch_idx": torch.tensor(idx),
        "coords": torch.tensor([lonlat[k] for k in idx], dtype=torch.float32),
        "emb": torch.cat(emb),
    }
