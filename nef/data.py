import math

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

CLASS_CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype="uint8")
NUM_CLASSES = len(CLASS_CODES)

# Rough continent boxes (lon_min, lon_max, lat_min, lat_max) for spatial holdouts.
REGIONS = {
    "australia": (112.0, 154.0, -44.0, -10.0),
    "south_america": (-82.0, -34.0, -56.0, 12.5),
    "rhineland": (4.97, 9.23, 49.35, 52.05),  # 300 km x 300 km around Bonn (regional tests)
    "europe_wc": (-10.0, 20.0, 40.0, 56.0),  # western/central Europe (regional tests)
}


def load(path):
    """(lon, lat) float32 [N, 2] and class indices [N] from a WorldCover parquet file."""
    table = pq.read_table(path, columns=["worldcover", "geometry"])
    lon = pc.struct_field(table["geometry"], "x").to_numpy()
    lat = pc.struct_field(table["geometry"], "y").to_numpy()
    coords = torch.from_numpy(np.column_stack((lon, lat)).astype("float32"))
    targets = torch.from_numpy(np.searchsorted(CLASS_CODES, table["worldcover"].to_numpy()))
    return coords, targets


def region_box(region):
    """(lon0, lon1, lat0, lat1) of a REGIONS name or "lon0,lon1,lat0,lat1"; None otherwise."""
    if region == "none" or region.startswith("blocks:"):
        return None
    return REGIONS.get(region) or tuple(float(v) for v in region.split(","))


def region_mask(coords, region, seed=0):
    """Points in the holdout region; "none" selects nothing.

    region: a REGIONS name, a "lon0,lon1,lat0,lat1" box, or "blocks:SIZE:FRAC" = a random
    FRAC of all SIZE°×SIZE° lon/lat tiles (chosen by `seed`), i.e. gaps to interpolate across.
    """
    if region == "none":
        return torch.zeros(len(coords), dtype=torch.bool)
    lon, lat = coords[:, 0], coords[:, 1]
    if region.startswith("blocks:"):
        size, frac = (float(v) for v in region.split(":")[1:])
        ncol, nrow = math.ceil(360 / size), math.ceil(180 / size)
        col = ((lon + 180) / size).long().clamp(0, ncol - 1)
        row = ((lat + 90) / size).long().clamp(0, nrow - 1)
        held = torch.rand(ncol * nrow, generator=torch.Generator().manual_seed(seed)) < frac
        return held[col * nrow + row]
    lon0, lon1, lat0, lat1 = region_box(region)
    return (lon >= lon0) & (lon <= lon1) & (lat >= lat0) & (lat <= lat1)


def split(coords, val_frac, holdout, seed):
    """Index tensors {train, val, holdout}, fixed by `seed` (not the training seed).

    holdout: every point in the region (blocks: gaps; a continent: extrapolation).
    val: a random val_frac of *all* points, drawn from outside the region (interpolation).
    train: the rest.
    """
    in_region = region_mask(coords, holdout, seed)
    rest = (~in_region).nonzero().squeeze(1)
    rest = rest[torch.randperm(len(rest), generator=torch.Generator().manual_seed(seed))]
    n_val = round(val_frac * len(coords))
    return {
        "train": rest[n_val:].sort().values,
        "val": rest[:n_val].sort().values,
        "holdout": in_region.nonzero().squeeze(1),
    }


def jitter(coords, km):
    """Uniform offset inside a km x km square around each (lon, lat)."""
    dy, dx = (torch.rand(2, len(coords), device=coords.device) - 0.5) * km
    lat = (coords[:, 1] + dy / 111.32).clamp(-90, 90)
    lon = coords[:, 0] + dx / (111.32 * torch.cos(torch.deg2rad(coords[:, 1])).clamp_min(1e-3))
    return torch.stack(((lon + 180) % 360 - 180, lat), 1)
