"""A better teacher from satellite embeddings, with two gates before it is written.

What it does
1. Trains a small network that sees ONLY the satellite embedding of a place, never its coordinates, and
   answers with a share for each of the 11 classes.
2. Joins that answer with the neighbour vote. It tries the embedding alone, weighted averages and a
   softened product, and keeps the way that is right most often on land set aside for this one choice.
3. Gate A. On blocks of land it never trained on, the joined answer must beat the vote alone by 2 points.
4. Gate B, the change of scale. The same must hold when the vote only gets a thinned grid. Our earlier
   learned methods won at their own spacing and lost at another. This one has no part that learned a spacing.
5. Only if both gates pass, it trains again on all labels and writes the teacher for all 15.5 million places.

Run it inside a job with a graphics card       python -u aef_teacher.py
Needs the files that aef_fetch.py and the baseline with BASELINE_SAVE_PLACES=1 wrote to outputs/.
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F


def _env(name: str, default, kind=str):
    raw = os.environ.get("TEACHER_" + name)
    return default if raw is None or raw == "" else kind(raw)


LEVELS = tuple(int(v) for v in _env("LEVELS", "6,7,8").split(","))   # the layers that aef_fetch.py read
HIDDEN = _env("HIDDEN", 512, int)
STEPS_GATE = _env("STEPS_GATE", 6_000, int)        # training steps of the network that is tested at the gates
STEPS_FINAL = _env("STEPS_FINAL", 12_000, int)     # training steps of the final network, which sees all labels
BATCH = _env("BATCH", 16_384, int)
LR = _env("LR", 2e-3, float)
GATE_POINTS = _env("GATE_POINTS", 2.0, float)      # both gates ask for this many points over the vote, fixed before the run
FORCE = _env("FORCE", "0") in ("1", "true", "yes") # write the teacher even if a gate fails. Only for a look, never for an entry
OUT = Path(_env("OUT", "outputs"))
SET = _env("SET", "")                              # a word in the names of the places files, for a second, larger set
EXTRA = tuple(v for v in _env("EXTRA", "").split(",") if v)     # more feature files beside the embeddings, for example modis
NAME = _env("NAME", "")                            # a word added to the names of the report and of the teacher file
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


# ---------------------------------------------------------------------------------------------------------
# Tested helpers, taken as they are from our earlier work
# ---------------------------------------------------------------------------------------------------------
import random
import urllib.error
import urllib.request
from typing import Any
import pyarrow.parquet as pq


R_KM = 6371.0088                 # mean radius of the Earth in km
SPACING_KM = 5.00626             # middle distance between neighbouring training points
# The 11 ESA WorldCover class codes. Their order is the order of the 11 output scores.
CLASS_CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype=np.uint8)
NUM_CLASSES = len(CLASS_CODES)
# Share of each class among the 5,504,940 training points.
CLASS_PRIOR = np.array(
    [0.32301, 0.07415, 0.23549, 0.09122, 0.00726, 0.16375, 0.01794, 0.04643, 0.01594, 0.00118, 0.02364],
    dtype=np.float32,
)
TRAIN_FILENAME = "worldcover_train.parquet"
TRAIN_GDRIVE_ID = "1cJYy7f52VWs19yz3fgNGJWWvh5hzZgb_"   # the organisers' public file of the 5 km training grid


def _download_training_file(target: Path) -> None:
    """Fetch the 34 MB training file from the organisers' public link and save it as `target`.

    Why this way. A plain download can hand back a web page instead of the file, or stop half way. So the bytes
    go into a temporary file first, the first four bytes must spell PAR1 (the mark of a parquet file), and only
    then the file gets its final name. A half-written file can therefore never be mistaken for the real one.
    Timeouts, broken connections and busy-server answers are tried again, up to four times, each time after a
    longer wait. Any other answer of the server stops at once.
    """
    url = f"https://drive.usercontent.google.com/download?id={TRAIN_GDRIVE_ID}&export=download&confirm=t"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as f:
                while chunk := resp.read(1 << 20):
                    f.write(chunk)
            with tmp.open("rb") as f:
                if f.read(4) != b"PAR1":
                    raise RuntimeError("the download is not a parquet file")
            tmp.replace(target)
            return
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504):
                raise
            last_error = err
        except (urllib.error.URLError, TimeoutError, ConnectionError, RuntimeError) as err:
            last_error = err
        time.sleep(2.0**attempt + random.random())
    raise RuntimeError(f"Could not download {TRAIN_FILENAME}: {last_error}")


def load_5km_data(data_dir: str | Path = "data") -> tuple[np.ndarray, np.ndarray]:
    """Load the 5 km training grid.

    In   the folder that holds (or will hold) the parquet file.
    Out  coords_f32 with shape [N, 2] (longitude, latitude in degrees, float32) and labels with shape [N]
         (class index 0 to 10, uint8). N is 5,504,940.

    Why float32. The grader hands the model float32 coordinates. Everything that must agree with the grader
    to the last bit (cell numbers, exact matches) has to start from the same float32 numbers, so the cast
    happens here, once, exactly as the grader does it.

    The file is looked for in `data_dir`. If it is not there, it is downloaded from the organisers' link.
    Only the training file is ever fetched.
    """
    candidates = [
        Path(data_dir) / TRAIN_FILENAME,
        Path(data_dir) / "healpix_5km_worldcover.parquet",      # the same file under an older name
    ]
    parquet_path = next((p for p in candidates if p.is_file()), None)
    if parquet_path is None:
        parquet_path = Path(data_dir) / TRAIN_FILENAME
        _download_training_file(parquet_path)

    table = pq.read_table(parquet_path)
    names = set(table.schema.names)
    if "geometry" in names:
        geom = table["geometry"].combine_chunks()
        lon = geom.field("x").to_numpy()
        lat = geom.field("y").to_numpy()
    else:
        lon = table["lon"].to_numpy()
        lat = table["lat"].to_numpy()
    codes = table["worldcover"].to_numpy()
    idx = np.searchsorted(CLASS_CODES, codes)
    # searchsorted gives a slot for any number, so check that every code really is one of the 11 classes.
    if np.any(idx >= NUM_CLASSES) or np.any(CLASS_CODES[np.minimum(idx, NUM_CLASSES - 1)] != codes):
        raise ValueError("Unknown WorldCover class code in the training file")
    if len(idx) != 5_504_940:
        raise ValueError(f"The training file has {len(idx):,} rows, expected 5,504,940. Delete it and load again.")
    labels = idx.astype(np.uint8)
    coords_f32 = np.column_stack((lon, lat)).astype(np.float32)
    return coords_f32, labels


def to_xyz_f64(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Longitude and latitude in degrees to points on the unit sphere, shape [N, 3], float64.

    Why x, y, z. Straight-line distance between two such points is a true measure of how far apart they are on
    the globe, with no trouble at the poles or at the date line. Nearest-neighbour searches use it.
    """
    lo = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    la = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    cos_la = np.cos(la)
    return np.column_stack((cos_la * np.cos(lo), cos_la * np.sin(lo), np.sin(la)))


def _healpix_prep_f32(lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared first step of the HEALPix cell number, all in float32.

    Out  tt (longitude as a number from 0 to 4, one unit per quarter turn), theta (latitude in radians),
         z = sin(latitude) and its absolute value.
    """
    lon = np.asarray(lon_deg, dtype=np.float32)
    lat = np.asarray(lat_deg, dtype=np.float32)
    lon_m = lon - np.float32(360.0) * np.floor(lon / np.float32(360.0))
    lon_m = np.where(lon_m < np.float32(0.0), lon_m + np.float32(360.0), lon_m)
    lon_m = np.where(lon_m >= np.float32(360.0), np.float32(0.0), lon_m)
    tt = lon_m / np.float32(90.0)
    tt = np.where(tt >= np.float32(4.0), np.float32(0.0), tt)
    theta = lat * np.float32(math.pi / 180.0)
    z = np.sin(theta)
    return tt, theta, z, np.abs(z)


def healpix_ring_np_f32(lon_deg: np.ndarray, lat_deg: np.ndarray, nside: int) -> np.ndarray:
    """HEALPix cell number of each point (RING numbering), computed with numpy in float32. Out int64 [N].

    HEALPix cuts the sphere into 12 * nside * nside cells of equal area. Cells are numbered ring by ring from
    north to south. This is the formula of Gorski et al. (2005) with two regions. In the belt around the equator
    (|z| <= 2/3) the cell follows from two diagonal counters jp and jm. In the two polar caps the rings get
    shorter, and the counters are taken from the distance to the pole.

    Why it is here. Equal-area cells are the fair way to thin the grid (one point per cell), to cut the land
    into blocks, and to build a coarse table of classes per region. Notebook 01 builds the same formula as ONNX
    nodes, where the rounding of the grader's own runtime decides.

    The cap uses sin of half the angle to the pole. The textbook form sqrt(3 * (1 - |z|)) loses digits near the
    pole, because 1 - |z| is then a difference of two almost equal numbers.
    """
    tt, theta, z, za = _healpix_prep_f32(lon_deg, lat_deg)
    nl4 = 4 * nside
    ncap = 2 * nside * (nside - 1)
    npix = 12 * nside * nside

    # Belt around the equator. The + 2 * nl4 keeps the number positive before the whole-number division.
    temp1 = np.float32(nside) * (np.float32(0.5) + tt)
    temp2 = np.float32(nside) * (z * np.float32(0.75))
    jp = np.maximum(np.floor(temp1 - temp2).astype(np.int64), 0)
    jm = np.maximum(np.floor(temp1 + temp2).astype(np.int64), 0)
    ir = nside + 1 + jp - jm
    kshift = 1 - (ir & 1)
    ip_eq = ((jp + jm - nside + kshift + 1 + 2 * nl4) // 2) % nl4
    pix_eq = ncap + (ir - 1) * nl4 + ip_eq

    # Polar caps.
    ntt = np.minimum(np.floor(tt).astype(np.int64), 3)
    tp = tt - ntt.astype(np.float32)
    half_colat = np.float32(0.5) * (np.float32(0.5 * math.pi) - np.abs(theta))
    tmp = np.float32(nside * math.sqrt(6.0)) * np.sin(half_colat)
    jp_p = np.maximum(np.floor(tmp * tp).astype(np.int64), 0)
    jm_p = np.maximum(np.floor(tmp * (np.float32(1.0) - tp)).astype(np.int64), 0)
    ir_p = np.minimum(jp_p + jm_p + 1, nside)
    ip_p = np.floor(tt * ir_p.astype(np.float32)).astype(np.int64) % (4 * ir_p)
    pix_n = 2 * ir_p * (ir_p - 1) + ip_p
    pix_s = npix - 2 * ir_p * (ir_p + 1) + ip_p
    pix_pol = np.where(z > np.float32(0.0), pix_n, pix_s)
    return np.where(za <= np.float32(2.0 / 3.0), pix_eq, pix_pol)


def thin_to_spacing(coords_f32: np.ndarray, size_km: float) -> np.ndarray:
    """Pick one point per equal-area cell of about `size_km`. Out the sorted row numbers of the kept points.

    How. Every point gets its HEALPix cell. Inside a cell, the point nearest to the middle of the cell's own
    points is kept.

    Why not a random point per cell, and why not cells cut along latitude and longitude. A copy of the grid is
    only a fair stand-in for the real test if its kept points are spread as evenly as the real grid. A random
    pick leaves pairs of kept points that almost touch and holes twice the cell size. Cells whose width is set
    by the latitude of each single point turn into long slanted strips far from the equator. Equal-area cells
    and the pick nearest to the middle avoid both.
    """
    lon32 = np.asarray(coords_f32[:, 0], dtype=np.float32)
    lat32 = np.asarray(coords_f32[:, 1], dtype=np.float32)
    xyz = to_xyz_f64(lon32, lat32)
    nside = max(1, int(round(R_KM / size_km * math.sqrt(math.pi / 3.0))))
    pix = healpix_ring_np_f32(lon32, lat32, nside=nside)
    counts = np.bincount(pix)
    c_x = np.bincount(pix, weights=xyz[:, 0], minlength=len(counts)) / np.maximum(counts, 1)
    c_y = np.bincount(pix, weights=xyz[:, 1], minlength=len(counts)) / np.maximum(counts, 1)
    c_z = np.bincount(pix, weights=xyz[:, 2], minlength=len(counts)) / np.maximum(counts, 1)
    norm = np.sqrt(c_x * c_x + c_y * c_y + c_z * c_z) + 1e-12
    dx = xyz[:, 0] - (c_x / norm)[pix]
    dy = xyz[:, 1] - (c_y / norm)[pix]
    dz = xyz[:, 2] - (c_z / norm)[pix]
    d2 = dx * dx + dy * dy + dz * dz
    order = np.lexsort((d2, pix))            # by cell, and inside a cell by distance to the middle
    sp = pix[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = sp[1:] != sp[:-1]
    return np.sort(order[first])


def spatial_blocks(coords_f32: np.ndarray, block_km: float = 200.0) -> np.ndarray:
    """Number of the block of land each point lies in. Blocks are equal-area cells of about `block_km`."""
    nside = max(1, int(round(R_KM / block_km * math.sqrt(math.pi / 3.0))))
    return healpix_ring_np_f32(coords_f32[:, 0], coords_f32[:, 1], nside=nside)


def training_block_mask(block_ids: np.ndarray) -> np.ndarray:
    """True for the blocks used for fitting (about 30 %), False for the blocks used for scoring (about 70 %).

    The choice depends only on the block number, through a fixed scramble of its digits. So the same piece of
    land is on the same side in every copy of the grid, whatever its spacing. Weights fitted on one copy can
    then be scored on another copy without ever having seen that land.
    """
    h = ((np.asarray(block_ids, dtype=np.uint64) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)) % np.uint64(10)
    return h < np.uint64(3)


def block_accuracy_gain(ok_candidate: np.ndarray, ok_baseline: np.ndarray, blocks: np.ndarray) -> dict[str, Any]:
    """How much more often a candidate is right than a baseline, with an honest error bar.

    In   two arrays of right (True) or wrong (False) on the same points, and the block number of every point.
    Out  gain_pts (difference in percentage points), two_se (twice the standard error), significant
         (gain above two_se) and a verdict in words.

    Why by blocks. Neighbouring points are right or wrong together, so counting each point as an independent
    trial makes the error bar far too small. Here a whole 200 km block counts as one unit. Blocks differ in
    size, so the gain is a ratio (sum of differences over sum of points) and the error bar is the usual one
    for such a ratio over clusters.
    """
    diff = (ok_candidate.astype(np.float64) - ok_baseline.astype(np.float64)) * 100.0
    uniq_b, inv = np.unique(blocks, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=diff)
    n_tot = float(len(diff))
    mean_gain = float(diff.mean())
    if len(uniq_b) < 2:
        return {"gain_pts": round(mean_gain, 4), "two_se": 99.0, "significant": False, "verdict": "no clear difference"}
    resid = sums - counts * mean_gain
    var = (len(uniq_b) / (len(uniq_b) - 1.0)) * float((resid * resid).sum()) / (n_tot * n_tot)
    two_se = 2.0 * math.sqrt(max(var, 0.0))
    verdict = "clearly ahead" if mean_gain > two_se else "clearly behind" if mean_gain < -two_se else "no clear difference"
    return {
        "gain_pts": round(mean_gain, 4),
        "two_se": round(two_se, 4),
        "significant": bool(mean_gain > two_se),
        "verdict": verdict,
    }


def query_vote_teacher(
    tree: cKDTree, train_labels: np.ndarray, query_coords: np.ndarray, loo: bool = False, k_nb: int = 32,
    power: float = 1.0, smooth_km: float = 0.1 * SPACING_KM, batch: int = 100_000,
) -> np.ndarray:
    """Class shares of the neighbour vote at each query place (`loo=True` leaves out the point itself)."""
    n = len(query_coords)
    probs = np.empty((n, NUM_CLASSES), dtype=np.float32)
    kq = k_nb + 1 if loo else k_nb
    prior = CLASS_PRIOR.astype(np.float64)[None, :] * 0.01
    for s in range(0, n, batch):
        q = query_coords[s : s + batch]
        d, idx = tree.query(to_xyz_f64(q[:, 0], q[:, 1]), k=kq, workers=N_CORES)
        if loo:
            d, idx = d[:, 1:], idx[:, 1:]
        km = 2.0 * R_KM * np.arcsin(np.clip(0.5 * d, 0.0, 1.0))
        w = 1.0 / np.power(km + smooth_km, power)
        nb_c = train_labels[idx]
        sc = np.broadcast_to(prior, (len(q), NUM_CLASSES)).copy()
        for c in range(NUM_CLASSES):
            sc[:, c] += (w * (nb_c == c)).sum(axis=1)
        sc /= sc.sum(axis=1, keepdims=True)
        probs[s : s + batch] = sc.astype(np.float32)
    return probs

# ---------------------------------------------------------------------------------------------------------
# The network and the way the two witnesses are joined
# ---------------------------------------------------------------------------------------------------------
class EmbeddingNet(nn.Module):
    """Satellite embedding in, 11 class scores out. It never sees where the place is."""

    def __init__(self, in_dim: int, hidden: int = 512):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


RULES = ([("embedding", 1.0)] + [("mix", w) for w in (0.5, 0.6, 0.7, 0.8, 0.9)]
         + [("product", s) for s in (0.15, 0.3, 0.5)])


def combine(vote_shares: np.ndarray, emb_shares: np.ndarray, rule: tuple, valid: np.ndarray) -> np.ndarray:
    """Join the vote's shares and the embedding network's shares into one answer. Out shares that sum to 1.

    Three ways. The run picks the best one on land that is neither fitted nor scored.
    "embedding"  the embedding network alone.
    "mix"        a weighted average. The number is the weight of the embedding network.
    "product"    the two multiplied, with the vote weakened (the number is its strength) and never allowed to
                 rule a class out completely. A plain product let the vote veto every class that none of the
                 neighbours has, and that cost 1.5 points in our first run.
    A place without an embedding always gets the vote alone.
    """
    kind, k = rule
    v = vote_shares.astype(np.float32)
    e = emb_shares.astype(np.float32)
    if kind == "embedding":
        out = e.copy()
    elif kind == "mix":
        out = k * e + (1.0 - k) * v
    elif kind == "product":
        logit = k * np.log(v + 0.02) + np.log(e + 1e-6)
        logit -= logit.max(axis=1, keepdims=True)
        out = np.exp(logit)
        out /= out.sum(axis=1, keepdims=True)
    else:
        raise ValueError(rule)
    out[~valid] = v[~valid]
    return out


def train_net(x_gpu: torch.Tensor, y_gpu: torch.Tensor, pool: torch.Tensor, steps: int, name: str,
              check: torch.Tensor | None = None) -> tuple[EmbeddingNet, int]:
    """Train on the rows listed in `pool`. The data already sits on the graphics card, so no step waits for a copy.

    With `check`, rows of land that is not trained on, the network is tested there every 500 steps. The state
    that was best there is the one returned, together with its step. A network of this kind learns its
    training blocks by heart when it trains too long, and is then worse on new land. Our run with a wider
    network and 20,000 steps fell from 81.3 % to 74.5 % that way.
    """
    torch.manual_seed(0)
    net = EmbeddingNet(x_gpu.shape[1], HIDDEN).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=LR / 20)
    gen = torch.Generator(device=DEVICE).manual_seed(1)
    best_acc, best_step, best_state, acc = -1.0, steps, None, 0.0
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        idx = pool[torch.randint(0, len(pool), (BATCH,), device=DEVICE, generator=gen)]
        loss = F.cross_entropy(net(x_gpu[idx].float() / 127.0), y_gpu[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if check is not None and (step % 500 == 0 or step == steps):
            with torch.no_grad():
                acc = float((net(x_gpu[check].float() / 127.0).argmax(1) == y_gpu[check]).float().mean())
            if acc > best_acc:
                best_acc, best_step = acc, step
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if step % 500 == 0 or step == steps:
            note = f" | on set-aside land {100 * acc:.2f} %, best {100 * best_acc:.2f} % at step {best_step:,}" if check is not None else ""
            print(f"[{name}] step {step:6,}/{steps:,} | loss {float(loss.detach()):.4f} | {step / (time.perf_counter() - t0):.0f} steps per second{note}", flush=True)
    if best_state is not None:
        net.load_state_dict(best_state)
    return net.eval(), best_step


@torch.no_grad()
def shares_of(net: EmbeddingNet, feats: list, valid: np.ndarray, rows: np.ndarray | None = None, chunk: int = 1_000_000) -> np.ndarray:
    """The network's class shares for rows of the feature files. A row without an embedding gets the common rate."""
    n = len(valid) if rows is None else len(rows)
    out = np.empty((n, NUM_CLASSES), dtype=np.float32)
    for s in range(0, n, chunk):
        sel = slice(s, min(n, s + chunk)) if rows is None else rows[s:s + chunk]
        x = torch.from_numpy(np.concatenate([np.asarray(f[sel]) for f in feats], axis=1)).to(DEVICE)
        p = F.softmax(net(x.float() / 127.0), dim=1).cpu().numpy()
        p[~np.asarray(valid[sel]).astype(bool)] = CLASS_PRIOR
        out[s:s + len(p)] = p
    return out


def main() -> None:
    assert DEVICE.type == "cuda", "this program needs a graphics card"
    for rule in RULES:                              # every way of joining must give shares that sum to 1
        probe = combine(np.full((2, NUM_CLASSES), 1 / NUM_CLASSES, np.float32), np.tile(CLASS_PRIOR, (2, 1)), rule, np.array([True, False]))
        assert abs(float(probe.sum()) - 2.0) < 1e-3, (rule, probe.sum())
    report = {"levels": list(LEVELS), "extra": list(EXTRA), "gate_points": GATE_POINTS, "when": time.strftime("%Y-%m-%d %H:%M:%S")}

    coords_f32, labels = load_5km_data()
    n_train = len(labels)
    places = np.load(OUT / f"places_train{SET}.npy", mmap_mode="r")
    assert bool((np.asarray(places[:n_train]) == coords_f32).all()), "the first rows of places_train.npy must be the training points"
    vote = np.load(OUT / f"vote_train{SET}.npy", mmap_mode="r")                 # the vote's shares, own label left out at training points
    feats = [np.load(OUT / f"aef_train{SET}_L{lv}.npy", mmap_mode="r") for lv in LEVELS]
    feats += [np.load(OUT / f"{stem}_train{SET}.npy", mmap_mode="r") for stem in EXTRA]       # for example modis_train.npy
    print(f"features per place: {sum(f.shape[1] for f in feats)} numbers from the layers {LEVELS} and the extra files {EXTRA}")
    valid_all = np.load(OUT / f"aef_train{SET}_valid.npy", mmap_mode="r")[:, 0]     # the finest layer decides
    assert len(vote) == len(places) == len(valid_all) and all(len(f) == len(places) for f in feats), (len(vote), len(places), len(valid_all))
    valid_train = np.asarray(valid_all[:n_train]).astype(bool)
    print(f"{n_train:,} training points, {len(places):,} places in all, embedding found at {100 * valid_train.mean():.2f} % of the training points")
    report["embedding_found_pct"] = round(100 * float(valid_train.mean()), 3)

    x_gpu = torch.from_numpy(np.concatenate([np.asarray(f[:n_train]) for f in feats], axis=1)).to(DEVICE)
    y_gpu = torch.from_numpy(labels.astype(np.int64)).to(DEVICE)

    # Blocks of land of 200 km. About 30 % are for fitting, the rest for scoring. Part of the fitting blocks picks the one setting.
    blocks = spatial_blocks(coords_f32, 200.0)
    fit = training_block_mask(blocks)
    pick = fit & (((blocks.astype(np.uint64) * np.uint64(40503)) >> np.uint64(4)) % np.uint64(5) == 0)
    fit_rows = np.flatnonzero(fit & ~pick & valid_train)
    pick_rows = np.flatnonzero(pick)
    score_rows = np.flatnonzero(~fit)
    print(f"fitting on {len(fit_rows):,} points, picking the setting on {len(pick_rows):,}, scoring on {len(score_rows):,}")

    check_rows = pick_rows[valid_train[pick_rows]]
    if len(check_rows) > 200_000:
        check_rows = np.sort(np.random.default_rng(1).choice(check_rows, 200_000, replace=False))
    net, best_step = train_net(x_gpu, y_gpu, torch.from_numpy(fit_rows).to(DEVICE), STEPS_GATE, "gate network",
                               check=torch.from_numpy(check_rows).to(DEVICE))
    print(f"the gate network was best on set-aside land at step {best_step:,} of {STEPS_GATE:,}, that state is used")
    report["best_step"] = int(best_step)
    vote_train = np.asarray(vote[:n_train]).astype(np.float32)

    # The one choice, how the two are joined. It is made on land that is neither fitted nor scored.
    emb_pick = shares_of(net, feats, valid_all, pick_rows)
    best_rule, best_acc = RULES[0], -1.0
    for rule in RULES:
        acc = float((combine(vote_train[pick_rows], emb_pick, rule, valid_train[pick_rows]).argmax(1) == labels[pick_rows]).mean())
        print(f"   {rule[0]:<9} {rule[1]:<4}: {100 * acc:.2f} % right on the picking blocks")
        if acc > best_acc:
            best_rule, best_acc = rule, acc
    print(f"picked: {best_rule[0]} {best_rule[1]}")
    report["rule"] = list(best_rule)

    # Gate A, at the full grid. The vote here is the leave-one-out vote, so every neighbour is 5 km away or more.
    emb_score = shares_of(net, feats, valid_all, score_rows)
    y_score = labels[score_rows]
    ok_vote = vote_train[score_rows].argmax(1) == y_score
    ok_emb = emb_score.argmax(1) == y_score
    ok_join = combine(vote_train[score_rows], emb_score, best_rule, valid_train[score_rows]).argmax(1) == y_score
    gate_a = block_accuracy_gain(ok_join, ok_vote, blocks[score_rows])
    print(f"GATE A, full grid | vote alone {100 * ok_vote.mean():.2f} % | embedding alone {100 * ok_emb.mean():.2f} % | "
          f"joined {100 * ok_join.mean():.2f} % | gain {gate_a['gain_pts']:+.2f} points, plus or minus {gate_a['two_se']:.2f}, {gate_a['verdict']}")
    report["gate_a"] = {"vote": round(100 * float(ok_vote.mean()), 3), "embedding": round(100 * float(ok_emb.mean()), 3),
                        "joined": round(100 * float(ok_join.mean()), 3), **gate_a}

    # Gate B, the change of scale. The vote only gets a thinned copy of the grid. Nothing else changes.
    report["gate_b"] = {}
    score_set = np.zeros(n_train, dtype=bool)
    score_set[score_rows] = True
    slot = np.full(n_train, -1, dtype=np.int64)
    slot[score_rows] = np.arange(len(score_rows))
    rng = np.random.default_rng(0)
    for spacing in (25.0, 10.0):
        kept = thin_to_spacing(coords_f32, spacing)
        hidden = score_set.copy()
        hidden[kept] = False
        rows = np.flatnonzero(hidden)
        if len(rows) > 600_000:
            rows = np.sort(rng.choice(rows, 600_000, replace=False))
        tree = cKDTree(to_xyz_f64(coords_f32[kept, 0], coords_f32[kept, 1]))
        coarse = query_vote_teacher(tree, labels[kept], coords_f32[rows], loo=False, power=1.0, smooth_km=0.1 * spacing)
        ok_v = coarse.argmax(1) == labels[rows]
        ok_j = combine(coarse, emb_score[slot[rows]], best_rule, valid_train[rows]).argmax(1) == labels[rows]
        g = block_accuracy_gain(ok_j, ok_v, blocks[rows])
        print(f"GATE B, grid thinned to {spacing:.0f} km | vote alone {100 * ok_v.mean():.2f} % | joined {100 * ok_j.mean():.2f} % | "
              f"gain {g['gain_pts']:+.2f} points, plus or minus {g['two_se']:.2f}, {g['verdict']}")
        report["gate_b"][f"{spacing:.0f} km"] = {"vote": round(100 * float(ok_v.mean()), 3), "joined": round(100 * float(ok_j.mean()), 3), **g}
        del tree

    passed_a = gate_a["significant"] and gate_a["gain_pts"] >= GATE_POINTS
    passed_b = all(g["significant"] and g["gain_pts"] >= GATE_POINTS for g in report["gate_b"].values())
    report["gate_a_passed"], report["gate_b_passed"] = bool(passed_a), bool(passed_b)
    print(f"GATE A PASSED {passed_a} | GATE B PASSED {passed_b} | each asks for {GATE_POINTS} points over the vote, clearly")
    (OUT / f"teacher_report{SET}{NAME}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    if not (passed_a and passed_b) and not FORCE:
        print("A gate failed, so no teacher file is written. The numbers are in outputs/teacher_report.json.")
        return

    # The final network sees all labels. Its shares, joined with the vote, are the teacher for all places.
    del net
    gc.collect()
    # The final network gets as many passes over its data as the gate network had at its best step, and no more.
    final_pool = np.flatnonzero(valid_train)
    steps_final = max(1_000, min(STEPS_FINAL, int(round(best_step * len(final_pool) / max(len(fit_rows), 1)))))
    print(f"final network: {steps_final:,} steps on {len(final_pool):,} points, the same number of passes as the gate network at its best step")
    report["steps_final"] = int(steps_final)
    final, _ = train_net(x_gpu, y_gpu, torch.from_numpy(final_pool).to(DEVICE), steps_final, "final network")
    n_all = len(places)
    teacher = np.lib.format.open_memmap(OUT / f"teacher_train{SET}{NAME}.npy", mode="w+", dtype=np.float16, shape=(n_all, NUM_CLASSES))
    same = 0
    t0 = time.perf_counter()
    for s in range(0, n_all, 1_000_000):
        rows = np.arange(s, min(n_all, s + 1_000_000))
        v = np.asarray(vote[rows]).astype(np.float32)
        joined = combine(v, shares_of(final, feats, valid_all, rows), best_rule, np.asarray(valid_all[rows]).astype(bool))
        teacher[rows] = joined.astype(np.float16)
        same += int((joined.argmax(1) == v.argmax(1)).sum())
    teacher.flush()
    report["teacher_same_top_class_as_vote_pct"] = round(100 * same / n_all, 3)
    report["teacher_file"] = f"teacher_train{SET}{NAME}.npy"
    (OUT / f"teacher_report{SET}{NAME}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"teacher written for {n_all:,} places in {time.perf_counter() - t0:.0f} s to {OUT / f'teacher_train{SET}{NAME}.npy'}")
    print(f"its top class is the vote's top class at {100 * same / n_all:.2f} % of the places")


if __name__ == "__main__":
    main()
