"""Read the coarse layers of the AlphaEarth satellite embeddings at our places.

What it is for. Rule 2 of the hackathon allows AlphaEarth embeddings. An embedding is a list of 64 numbers
that a large model made from a year of satellite images of one spot. This program reads those numbers at
every one of our places. A second program, aef_teacher.py, turns them into a better teacher.

The data. One file per square of about 82 km, about 3 GB each, far too big to download. But every file also
holds small layers in which each pixel is the average of many pixels. They sit at the very start of the
file. So one request for the first 1.4 MB of a file gives three layers at once
    layer 6   128 x 128 pixels   640 m per pixel
    layer 7    64 x  64 pixels   1.28 km per pixel
    layer 8    32 x  32 pixels   2.56 km per pixel

Two steps, so a problem in the second never costs a new download
    fetch    one request per file. The raw bytes go to disk, and one line per file goes to a log.
    sample   the raw bytes are unpacked and read at every place. No network is needed.

Run it inside a job on the cluster       python -u aef_fetch.py
Settings come from the environment, for example   AEF_LEVELS=7,8 AEF_FIRST_BYTES=420000 for a quarter of the data.
The dataset is produced by Google and Google DeepMind, licence CC-BY 4.0.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

try:
    import zstandard
except ImportError:
    sys.exit("The package zstandard is missing. Install it once on the login node with\n"
             f"  uv pip install --python {sys.executable} zstandard \"numpy==2.5.3\"")


def _env(name: str, default, kind=str):
    raw = os.environ.get("AEF_" + name)
    return default if raw is None or raw == "" else kind(raw)


YEAR = _env("YEAR", 2021, int)                     # the year of the WorldCover labels
LEVELS = tuple(int(v) for v in _env("LEVELS", "6,7,8").split(","))     # the layers to read, see the top of the file
FIRST_BYTES = _env("FIRST_BYTES", 1_400_000, int)  # the start of each file that is fetched in one request
FETCH_THREADS = _env("FETCH_THREADS", 48, int)     # the wall is waiting for answers, not our processor, so far more threads than cores
PHASE = _env("PHASE", "all")                       # "all", "fetch" or "sample"
OUT = Path(_env("OUT", "outputs"))
CACHE = OUT / "aef_cache"
RAW = CACHE / "raw"
LOG = CACHE / "fetch_log.jsonl"
SET = _env("SET", "")                              # a word in the names of the places files, for a second, larger set
PLACES = {"train": OUT / f"places_train{SET}.npy"} if SET else {"train": OUT / "places_train.npy", "fresh": OUT / "places_fresh.npy"}
BASE_URL = "https://data.source.coop/tge-labs/aef/v1/annual/"
INDEX_URL = BASE_URL + "aef_index.parquet"
USER_AGENT = "aef-coarse-reader"
N_CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
LEVEL_SIZE = {3: 1024, 4: 512, 5: 256, 6: 128, 7: 64, 8: 32, 9: 16}
RETRY_CODES = {429, 500, 502, 503, 504}


# ---------------------------------------------------------------------------------------------------------
# Network. Every request has a time limit. Only failures that can pass by themselves are tried again,
# each time after a longer wait with a random part, so many threads do not all come back at once.
# ---------------------------------------------------------------------------------------------------------
def http_get(url: str, start: int | None = None, end: int | None = None, timeout: float = 60.0, tries: int = 6) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if start is None:
                    return resp.read()
                # If a server ignores the range and sends the whole 3 GB file, read only what was asked for.
                return resp.read(end - start + 1)
        except urllib.error.HTTPError as exc:
            if exc.code == 416:                       # the file is shorter than the range asked for
                return b""
            if exc.code not in RETRY_CODES:
                raise
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = exc
        time.sleep(min(60.0, 1.5 * 2 ** attempt) + random.uniform(0.0, 1.0))
    raise RuntimeError(f"gave up on {url} after {tries} tries: {last}")


# ---------------------------------------------------------------------------------------------------------
# Longitude and latitude to the metres of a UTM zone. The files are laid out in those metres.
# ---------------------------------------------------------------------------------------------------------
def utm_forward(lon_deg: np.ndarray, lat_deg: np.ndarray, zone: int) -> tuple[np.ndarray, np.ndarray]:
    """WGS 84 longitude and latitude to easting and northing of one UTM zone, in metres, counted from the equator.

    The standard series for the transverse Mercator projection. Good to a millimetre inside a zone.
    For the southern half of the globe the files add 10,000,000 m to the northing, the caller does that.
    """
    a, f = 6378137.0, 1.0 / 298.257223563
    n = f / (2.0 - f)
    big_a = a / (1.0 + n) * (1.0 + n ** 2 / 4.0 + n ** 4 / 64.0)
    a1 = n / 2.0 - 2.0 * n ** 2 / 3.0 + 5.0 * n ** 3 / 16.0
    a2 = 13.0 * n ** 2 / 48.0 - 3.0 * n ** 3 / 5.0
    a3 = 61.0 * n ** 3 / 240.0
    phi = np.deg2rad(np.clip(np.asarray(lat_deg, dtype=np.float64), -89.99, 89.99))
    lam = np.deg2rad(np.asarray(lon_deg, dtype=np.float64)) - math.radians(zone * 6.0 - 183.0)
    lam = (lam + np.pi) % (2.0 * np.pi) - np.pi
    s = 2.0 * math.sqrt(n) / (1.0 + n)
    t = np.sinh(np.arctanh(np.sin(phi)) - s * np.arctanh(s * np.sin(phi)))
    xi = np.arctan2(t, np.cos(lam))
    eta = np.arctanh(np.sin(lam) / np.sqrt(1.0 + t * t))
    east = 500_000.0 + 0.9996 * big_a * (eta + a1 * np.cos(2 * xi) * np.sinh(2 * eta) + a2 * np.cos(4 * xi) * np.sinh(4 * eta)
                                         + a3 * np.cos(6 * xi) * np.sinh(6 * eta))
    north = 0.9996 * big_a * (xi + a1 * np.sin(2 * xi) * np.cosh(2 * eta) + a2 * np.sin(4 * xi) * np.cosh(4 * eta)
                              + a3 * np.sin(6 * xi) * np.cosh(6 * eta))
    return east, north


def parse_polygon_wkb(blob: bytes) -> np.ndarray:
    """The corner points [n, 2] (longitude, latitude) of a simple polygon stored in the common binary form."""
    order = "<" if blob[0] == 1 else ">"
    kind = struct.unpack_from(order + "I", blob, 1)[0] & 0xFF
    pos = 5
    if kind == 6:                                  # a multi polygon, take its first polygon
        pos += 4
        order = "<" if blob[pos] == 1 else ">"
        pos += 5
    n_rings = struct.unpack_from(order + "I", blob, pos)[0]
    n_pts = struct.unpack_from(order + "I", blob, pos + 4)[0]
    assert n_rings >= 1 and n_pts >= 4
    return np.frombuffer(blob, dtype=order + "f8", count=2 * n_pts, offset=pos + 8).reshape(n_pts, 2)


# ---------------------------------------------------------------------------------------------------------
# The file format. A BigTIFF with 14 image layers. Layer 0 is the full picture, each next one is half as wide.
# ---------------------------------------------------------------------------------------------------------
_TYPE = {1: "B", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d", 16: "Q", 17: "q", 18: "Q"}
_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 11: 4, 12: 8, 16: 8, 17: 8, 18: 8}


def parse_layers(data: bytes) -> list[dict]:
    """The image layers of a file, read from its first bytes. Each layer says where its 64 pieces sit in the file."""
    if data[:2] != b"II" or struct.unpack_from("<H", data, 2)[0] != 43:
        raise ValueError("not a little-endian BigTIFF")
    off = struct.unpack_from("<Q", data, 8)[0]
    layers = []
    while off and len(layers) < 20:
        if off + 8 > len(data):
            raise ValueError("the layer tables reach beyond the fetched bytes")
        n = struct.unpack_from("<Q", data, off)[0]
        tags = {}
        for i in range(n):
            e = off + 8 + 20 * i
            tag, typ, cnt = struct.unpack_from("<HHQ", data, e)
            if tag not in (256, 257, 259, 277, 284, 317, 322, 323, 324, 325, 34264) or typ not in _TYPE:
                continue
            size = _SIZE[typ] * cnt
            p = e + 12 if size <= 8 else struct.unpack_from("<Q", data, e + 12)[0]
            if p + size > len(data):
                raise ValueError("a layer table reaches beyond the fetched bytes")
            tags[tag] = struct.unpack_from("<" + _TYPE[typ] * cnt, data, p)
        one = lambda t, d=None: tags[t][0] if t in tags else d
        layers.append({
            "width": one(256), "height": one(257), "compression": one(259), "samples": one(277, 1), "planar": one(284, 1),
            "predictor": one(317, 1), "tile_w": one(322), "tile_h": one(323),
            "offsets": tags.get(324, ()), "counts": tags.get(325, ()), "matrix": tags.get(34264),
        })
        off = struct.unpack_from("<Q", data, off + 8 + 20 * n)[0]
    return layers


_local = threading.local()


def unpack_layer(data: bytes, layer: dict) -> np.ndarray:
    """One layer as numbers [64, height, width], whole numbers from -127 to 127, with -128 for "no data"."""
    w, h, tw, th = layer["width"], layer["height"], layer["tile_w"], layer["tile_h"]
    if layer["samples"] != 64 or layer["planar"] != 2 or layer["compression"] != 50000 or layer["predictor"] != 1:
        raise ValueError(f"unexpected layer settings {dict((k, layer[k]) for k in ('samples', 'planar', 'compression', 'predictor'))}")
    if len(layer["offsets"]) != 64 or w > tw or h > th:
        raise ValueError("this reader handles layers that fit in one piece per channel")
    if not hasattr(_local, "zstd"):
        _local.zstd = zstandard.ZstdDecompressor()
    out = np.empty((64, h, w), dtype=np.int8)
    for band in range(64):
        off, cnt = layer["offsets"][band], layer["counts"][band]
        if cnt == 0:
            out[band] = -128
            continue
        if off + cnt > len(data):
            raise ValueError("a piece of the layer is not in the fetched bytes")
        flat = np.frombuffer(_local.zstd.decompress(data[off:off + cnt], max_output_size=tw * th), dtype=np.int8)
        if flat.size == tw * th:                   # the piece is stored at full piece size, the picture sits in its first rows
            out[band] = flat.reshape(th, tw)[:h, :w]
        elif flat.size == w * h:
            out[band] = flat.reshape(h, w)
        else:
            raise ValueError(f"a piece unpacked to {flat.size} numbers, expected {tw * th} or {w * h}")
    return out


def bytes_needed(layers: list[dict], levels: tuple[int, ...]) -> int:
    return max(o + c for lv in levels for o, c in zip(layers[lv]["offsets"], layers[lv]["counts"]))


# ---------------------------------------------------------------------------------------------------------
# Reading a layer at places
# ---------------------------------------------------------------------------------------------------------
def sample_layer(q: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Blend the four pixels around each place by distance. Out [n, 64] as whole numbers times 127, and which rows are valid.

    q is [64, size, size]. u counts pixels to the east and v pixels to the north, with 0 at the middle of the
    first pixel. Row 0 of these files is the southern edge. The stored numbers are first turned back into
    real values, sign(x) * (x / 127.5)^2, then blended, then scaled to length 1 as the dataset asks.
    A pixel without data takes no part. A place with no valid pixel around it is marked not valid.
    """
    size = q.shape[1]
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    fx = (u - x0).astype(np.float32)
    fy = (v - y0).astype(np.float32)
    acc = np.zeros((64, len(u)), dtype=np.float32)
    wsum = np.zeros(len(u), dtype=np.float32)
    for dy, wy in ((0, 1.0 - fy), (1, fy)):
        for dx, wx in ((0, 1.0 - fx), (1, fx)):
            xi = np.clip(x0 + dx, 0, size - 1)
            yi = np.clip(y0 + dy, 0, size - 1)
            raw = q[:, yi, xi]
            weight = (wx * wy * (raw[0] != -128)).astype(np.float32)
            d = raw.astype(np.float32) / 127.5
            acc += weight * (d * np.abs(d))
            wsum += weight
    valid = wsum > 1e-6
    feat = acc / np.maximum(wsum, 1e-6)
    feat = feat / np.maximum(np.sqrt((feat * feat).sum(axis=0)), 1e-6)
    return np.where(valid, np.rint(feat * 127.0), 0.0).astype(np.int8).T, valid


def self_test() -> None:
    """Checks that need no network. They stop the program before any download if something is wrong."""
    east, north = utm_forward(np.array([9.0]), np.array([0.0]), 32)          # the middle line of zone 32 on the equator
    assert abs(east[0] - 500_000.0) < 1e-6 and abs(north[0]) < 1e-6, (east, north)
    e1, n1 = utm_forward(np.array([8.0, 10.0]), np.array([50.0, 50.0]), 32)  # left and right of the middle line mirror each other
    assert abs((e1[0] - 500_000.0) + (e1[1] - 500_000.0)) < 1e-6 and abs(n1[0] - n1[1]) < 1e-6
    e2, n2 = utm_forward(np.array([-79.387139]), np.array([43.642567]), 17)  # a published example, 630084 m east, 4833438 m north
    print(f"self-test: published example 630084, 4833438 gives {e2[0]:.0f}, {n2[0]:.0f}")
    assert abs(e2[0] - 630_084.0) < 30.0 and abs(n2[0] - 4_833_438.0) < 30.0, (e2, n2)
    q = np.empty((64, 4, 4), dtype=np.int8)                                   # a field with the same vector everywhere
    q[:] = np.linspace(-100, 100, 64).astype(np.int8)[:, None, None]
    feat, ok = sample_layer(q, np.array([0.3, 2.7, -0.4]), np.array([1.2, 3.4, 0.0]))
    assert bool(ok.all()) and np.abs(feat[0].astype(int) - feat[1].astype(int)).max() <= 1
    q[:, 0, 0] = -128                                                         # one pixel without data must be left out
    feat2, ok2 = sample_layer(q, np.array([0.2]), np.array([0.2]))
    assert bool(ok2[0]) and np.abs(feat2[0].astype(int) - feat[0].astype(int)).max() <= 1
    print("self-test passed")


# ---------------------------------------------------------------------------------------------------------
# Which file covers which place
# ---------------------------------------------------------------------------------------------------------
def load_index() -> dict:
    """The list of all files of the year, with the square each one covers. Downloaded once, 78 MB."""
    CACHE.mkdir(parents=True, exist_ok=True)
    local = CACHE / "aef_index.parquet"
    if not local.exists():
        t0 = time.perf_counter()
        blob = http_get(INDEX_URL, timeout=300.0)
        if blob[:4] != b"PAR1":
            raise RuntimeError("the index did not arrive as a parquet file")
        tmp = local.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(local)
        print(f"index downloaded, {len(blob) / 1e6:.0f} MB in {time.perf_counter() - t0:.0f} s")
    table = pq.read_table(local, columns=["path", "location", "year", "utm_zone", "utm_west", "utm_south", "utm_east", "utm_north", "geom"])
    year = table["year"].to_numpy()
    keep = np.flatnonzero(year == YEAR)
    col = lambda name: table[name].take(keep)
    idx = {
        "path": col("path").to_pylist(), "location": col("location").to_pylist(), "zone": np.array(col("utm_zone").to_pylist()),
        "west": col("utm_west").to_numpy(), "south": col("utm_south").to_numpy(),
        "east": col("utm_east").to_numpy(), "north": col("utm_north").to_numpy(),
    }
    print(f"index: {len(keep):,} files for {YEAR}. Example path {idx['path'][0]!r}, location {idx['location'][0]!r}")
    # Check our own metres against the corner points stored with a few files in the middle of a zone.
    checked = 0
    for i in np.linspace(0, len(keep) - 1, 400).astype(int):
        zone_no = int(idx["zone"][i][:-1])
        mid = zone_no * 6.0 - 183.0
        try:
            pts = parse_polygon_wkb(table["geom"][int(keep[i])].as_py())
        except Exception:                             # a shape stored in another form than expected is skipped, not fatal
            continue
        if np.abs(pts[:, 0] - mid).max() > 2.4 or np.abs(pts[:, 1]).max() > 80.0:
            continue                                  # squares cut at the edge of the zone prove nothing
        e, n = utm_forward(pts[:, 0], pts[:, 1], zone_no)
        if idx["zone"][i].endswith("S"):
            n = n + 10_000_000.0
        dist = np.minimum.reduce([np.abs(e - idx["west"][i]), np.abs(e - idx["east"][i]), np.abs(n - idx["south"][i]), np.abs(n - idx["north"][i])])
        assert float(dist.max()) < 5.0, f"file {idx['path'][i]}: its corner points lie {dist.max():.1f} m off its square"
        checked += 1
    if checked >= 20:
        print(f"positions checked against the corner points of {checked} files, all within 5 m")
    else:
        print(f"NOTE: only {checked} files could be checked against their corner points. The file's own position "
              "numbers are still compared with the index for every file in the sampling step.")
    return idx


def file_url(idx: dict, i: int) -> str:
    """The web address of a file. The index may name it as a web, s3 or gs address, the part after /annual/ is the same."""
    for text in (idx["location"][i], idx["path"][i]):
        if text and "/annual/" in text:
            return BASE_URL + text.split("/annual/", 1)[1]
    text = idx["path"][i] or idx["location"][i]
    if text.startswith("http"):
        return text
    return BASE_URL + text.lstrip("/")


def assign_places(lon: np.ndarray, lat: np.ndarray, idx: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every place the number of the file that covers it (-1 for none) and its metres in that file's zone."""
    n = len(lon)
    fid = np.full(n, -1, dtype=np.int32)
    east = np.zeros(n, dtype=np.float64)
    north = np.zeros(n, dtype=np.float64)
    by_zone = {}
    for i, z in enumerate(idx["zone"]):
        by_zone.setdefault(str(z), []).append(i)
    zone_no = np.clip(np.floor((lon.astype(np.float64) + 180.0) / 6.0).astype(np.int64) + 1, 1, 60)
    is_south = lat < 0

    def try_zone(rows: np.ndarray, z: int, hemi: str) -> None:
        files = by_zone.get(f"{z}{hemi}")
        if files is None or len(rows) == 0:
            return
        e, nn = utm_forward(lon[rows], lat[rows], z)
        if hemi == "S":
            nn = nn + 10_000_000.0
        got = np.full(len(rows), -1, dtype=np.int32)
        for f in files:
            inside = (got < 0) & (e >= idx["west"][f]) & (e < idx["east"][f]) & (nn >= idx["south"][f]) & (nn < idx["north"][f])
            got[inside] = f
        hit = got >= 0
        fid[rows[hit]], east[rows[hit]], north[rows[hit]] = got[hit], e[hit], nn[hit]

    for z in range(1, 61):
        for south in (False, True):
            rows = np.flatnonzero((zone_no == z) & (is_south == south))
            hemi, other = ("S", "N") if south else ("N", "S")
            try_zone(rows, z, hemi)
            for z2, h2 in ((z, other), (z - 1 if z > 1 else 60, hemi), (z + 1 if z < 60 else 1, hemi)):
                left = rows[fid[rows] < 0]            # places at the edge of a zone can lie in a neighbour's file
                try_zone(left, z2, h2)
    return fid, east, north


# ---------------------------------------------------------------------------------------------------------
# Step 1, fetch. The raw bytes go to disk first, with one log line per file.
# ---------------------------------------------------------------------------------------------------------
_log_lock = threading.Lock()


def fetch_one(i: int, url: str) -> dict:
    """Make sure the raw bytes of one file on disk reach far enough for the wanted layers. Out the bytes fetched."""
    target = RAW / f"{i}.bin"
    t0 = time.perf_counter()
    if target.exists():
        size = target.stat().st_size
        with open(target, "rb") as f:
            head = f.read(min(size, 400_000))          # the layer tables sit in the first 88 KB
        need = bytes_needed(parse_layers(head), LEVELS)
        if size >= need:
            return {"file": i, "fetched": 0}
        data = target.read_bytes()                     # too short for a finer layer, so it gets its missing end
        fetched = 0
    else:
        data = http_get(url, 0, FIRST_BYTES - 1)
        fetched = len(data)
        need = bytes_needed(parse_layers(data), LEVELS)
    if need > len(data):
        more = http_get(url, len(data), need - 1)
        data, fetched = data + more, fetched + len(more)
        if len(data) < need:
            raise RuntimeError(f"{url}: got {len(data)} of {need} bytes")
    tmp = target.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(target)
    line = {"file": i, "url": url, "bytes": len(data), "fetched": fetched, "seconds": round(time.perf_counter() - t0, 3),
            "sha1": hashlib.sha1(data).hexdigest(), "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    with _log_lock, open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
        f.flush()
    return {"file": i, "fetched": fetched}


def fetch_all(needed: np.ndarray, idx: dict) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    todo = [int(i) for i in needed]
    print(f"fetch: {len(todo):,} files are needed for the layers {LEVELS}. A file on disk that already reaches far enough is kept, "
          f"the others are fetched or get their missing end, with {FETCH_THREADS} threads", flush=True)
    t0 = time.perf_counter()
    last = t0
    done = total = touched = 0
    failed = []
    with ThreadPoolExecutor(max_workers=FETCH_THREADS) as pool:
        jobs = {pool.submit(fetch_one, i, file_url(idx, i)): i for i in todo}
        for job in as_completed(jobs):
            try:
                got = job.result()["fetched"]
                total += got
                touched += got > 0
            except Exception as exc:                  # keep going, the failures are listed at the end
                failed.append((jobs[job], repr(exc)[:200]))
            done += 1
            now = time.perf_counter()
            if now - last > 60.0 or done == len(todo):
                rate = done / (now - t0)
                print(f"fetch: {done:,}/{len(todo):,} files checked | {touched:,} fetched or extended | {total / 1e9:.1f} GB | "
                      f"{total / 1e6 / (now - t0):.1f} MB per second | about {(len(todo) - done) / max(rate, 1e-9) / 60:.0f} min left | "
                      f"failed {len(failed)}", flush=True)
                last = now
    if failed:
        print("fetch: these files failed, run the program again to retry them:")
        for i, why in failed[:20]:
            print("   ", i, why)
        if len(failed) > 0.02 * max(len(todo), 1):
            sys.exit("more than 2 percent of the files failed, stopping before the sampling")


# ---------------------------------------------------------------------------------------------------------
# Step 2, sample. Unpack every file from disk and read it at the places it covers.
# ---------------------------------------------------------------------------------------------------------
def sample_all(name: str, lonlat: np.ndarray, fid: np.ndarray, east: np.ndarray, north: np.ndarray, idx: dict) -> None:
    n = len(lonlat)
    order = np.argsort(fid, kind="stable")
    sorted_fid = fid[order]
    files = np.unique(sorted_fid[sorted_fid >= 0])
    # Before anything is written, check on the first file that the raw bytes hold every wanted layer.
    first = RAW / f"{int(files[0])}.bin"
    if not first.exists() or first.stat().st_size < bytes_needed(parse_layers(first.read_bytes()[:400_000]), LEVELS):
        sys.exit(f"the raw bytes on disk do not reach the layers {LEVELS}. Run the fetch step first (AEF_PHASE=all).")
    # The results go to new names and are swapped in at the very end. A run that fails leaves the old files as they were.
    final = {lv: OUT / f"aef_{name}{SET}_L{lv}.npy" for lv in LEVELS}
    final_valid = OUT / f"aef_{name}{SET}_valid.npy"
    part = lambda path: path.with_name(path.name + ".part")
    outs = {lv: np.lib.format.open_memmap(part(final[lv]), mode="w+", dtype=np.int8, shape=(n, 64)) for lv in LEVELS}
    valid = np.lib.format.open_memmap(part(final_valid), mode="w+", dtype=np.uint8, shape=(n, len(LEVELS)))
    starts = np.searchsorted(sorted_fid, files, side="left")
    ends = np.searchsorted(sorted_fid, files, side="right")
    shown = threading.Event()

    def work(k: int) -> int:
        i = int(files[k])
        rows = np.sort(order[starts[k]:ends[k]])
        path = RAW / f"{i}.bin"
        if not path.exists():
            return 0
        data = path.read_bytes()
        layers = parse_layers(data)
        m = layers[0]["matrix"]
        if m is not None:                             # the file's own position must match the index
            assert abs(m[3] - idx["west"][i]) < 1.0 and abs(m[7] - idx["south"][i]) < 1.0 and m[5] > 0, (m, idx["west"][i], idx["south"][i])
        span = idx["east"][i] - idx["west"][i]
        for col, lv in enumerate(LEVELS):
            q = unpack_layer(data, layers[lv])
            size = q.shape[1]
            assert size == LEVEL_SIZE[lv], (size, lv)
            pixel = span / size
            feat, ok = sample_layer(q, (east[rows] - idx["west"][i]) / pixel - 0.5, (north[rows] - idx["south"][i]) / pixel - 0.5)
            outs[lv][rows] = feat
            valid[rows, col] = ok
            if col == 0 and not shown.is_set():
                shown.set()
                d = q.astype(np.float32) / 127.5
                has = q[0] != -128
                length = np.sqrt(((d * np.abs(d)) ** 2).sum(axis=0))[has]
                print(f"first file: layer {lv} is {size} x {size}, {100 * has.mean():.0f} % of its pixels hold data, "
                      f"length of the vectors {length.mean():.3f} (must be close to 1)", flush=True)
        return len(rows)

    t0 = time.perf_counter()
    last = t0
    done = rows_done = 0
    with ThreadPoolExecutor(max_workers=max(1, N_CORES)) as pool:
        for got in pool.map(work, range(len(files))):
            done += 1
            rows_done += got
            now = time.perf_counter()
            if now - last > 60.0 or done == len(files):
                print(f"sample {name}: {done:,}/{len(files):,} files | {done / (now - t0):.1f} files per second | {rows_done:,} places", flush=True)
                last = now
    share = np.asarray(valid).mean(axis=0) * 100
    maps = list(outs.values()) + [valid]
    outs.clear()
    valid = None
    for arr in maps:                                  # write everything out and close the files before they are renamed
        arr.flush()
        handle = getattr(arr, "_mmap", None)
        if handle is not None:
            handle.close()
    del maps
    print(f"sample {name}: places with data " + ", ".join(f"layer {lv} {s:.2f} %" for lv, s in zip(LEVELS, share))
          + f" | places not covered by any file {100 * float((fid < 0).mean()):.2f} %")
    for lv in LEVELS:
        os.replace(part(final[lv]), final[lv])
    os.replace(part(final_valid), final_valid)


def main() -> None:
    self_test()
    for p in PLACES.values():
        if not p.exists():
            sys.exit(f"{p} is missing. Run the baseline once with BASELINE_SAVE_PLACES=1 first.")
    print(f"cores {N_CORES} | layers {LEVELS} | first bytes per file {FIRST_BYTES:,} | phase {PHASE}")
    idx = load_index()
    assigned = {}
    for name, p in PLACES.items():
        lonlat = np.load(p)
        t0 = time.perf_counter()
        fid, east, north = assign_places(lonlat[:, 0], lonlat[:, 1], idx)
        assigned[name] = (lonlat, fid, east, north)
        print(f"{name}: {len(lonlat):,} places, {100 * float((fid >= 0).mean()):.2f} % lie in a file, "
              f"{len(np.unique(fid[fid >= 0])):,} files, found in {time.perf_counter() - t0:.0f} s")
    needed = np.unique(np.concatenate([a[1][a[1] >= 0] for a in assigned.values()]))
    if PHASE in ("all", "fetch"):
        fetch_all(needed, idx)
    if PHASE in ("all", "sample"):
        for name, (lonlat, fid, east, north) in assigned.items():
            sample_all(name, lonlat, fid, east, north, idx)
    summary = {"year": YEAR, "levels": list(LEVELS), "files_needed": int(len(needed)),
               "raw_bytes": int(sum(f.stat().st_size for f in RAW.glob("*.bin"))) if RAW.exists() else 0}
    (CACHE / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("done", summary)


if __name__ == "__main__":
    main()
