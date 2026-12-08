# %% [markdown]
# # Hybrid test for the Neural Earth Fields task
#
# A network that reads learned grids. A place goes in and 11 land cover scores come out. It stores no training points and no list of corrections.
#
# Whether this kind counts as an implicit neural model under the hackathon rules is the organisers' call. Ask before one of these files is handed in.
#
# ## The model
#
# ```text
#               place (longitude, latitude)
#                           |
#           +---------------+----------------+
#           |                                |
#    the place as it is            the same place, turned
#           |                                |
#    grids on the 12 faces          grids on the 12 faces
#    coarse 48, fine 192            coarse 48, fine 192
#    12 numbers per cell            12 numbers per cell
#           |                                |
#           +---------------+----------------+
#                           |
#           48 numbers, blended between the cells
#                           |
#           a gate that weighs the 48 numbers
#                           |
#           joined with x, y, z on the globe
#                           |
#           sine layer, 128 wide, factor 30
#                           |
#           sine layer, 128 wide
#                           |
#           last layer, 11 scores
# ```
#
# The globe is cut into 12 faces of equal area. Each face carries a coarse and a fine grid of learned numbers. A place reads the four cells around it and blends them. The second copy of the grids is turned, so the seams and poles of one copy lie in the middle of the other.
#
# ## Two trainings of the same network
#
# | Run | Learns from | Tests | Gate, fixed before the run |
# |---|---|---|---|
# | `vote` | the neighbour vote at 15.5 million places | best guesses between the points | agrees with the vote at 95.5 % or more of 1 million fresh places, and under 450 s |
# | `labels` | the real labels at the 5,504,940 training points | fewest wrong training labels | gives back 80 % or more of the training labels |
#
# Everything else is the same in both runs, so a difference comes from the target alone.
#
# **Where we stop the grid.** The grids may hold at most as many numbers on land as there are training labels. Past that a grid has room to keep each label by itself, which would be a lookup table in disguise. With 48 and 192 cells per face side the grids hold about 0.55 numbers per label. With 256 for the fine grid it is about 0.96, and that is the line.
#
# It needs a graphics card. Both runs together take about 20 to 25 minutes on a T4, an estimate.

# %% [markdown]
# ## Cell 1 — Setup and settings
#
# **What it does.** Installs missing packages, picks the graphics card, and holds every switch of the notebook. A machine without `onnxruntime` gets version 1.22.0, the one the grader runs.
#
# **The switches**
# - `RUNS`. `"vote"`, `"labels"` or both. One training per entry.
# - `HEALPIX_NSIDES`, `N_FRAMES`, `CHANNELS`, `HIDDEN_DIM`. The size of the grids and of the small network. These are the values of our tested 12-face network.
# - `SIZE_WEIGHT`. The weight of a penalty that keeps the grids smooth, so the file packs well.
# - `GATE_AGREE_PCT`, `GATE_LABELS_BACK_PCT`. The two gates. They are set before the run and not changed after it.
# - `TEACHER_POWER`, `TEACHER_SMOOTH_SPACINGS`, `N_NEAR`, `N_EVEN`, `N_FRESH`. The neighbour vote and the places it is asked at, as in our tested runs.
# - `STEPS`, `BATCH`, `LR`, `LR_END`, `WEIGHT_DECAY`. The training, as in our tested runs.
# - `PLACES_FILE`, `TEACHER_FILE`. Training places and class shares read from files, for learning from another teacher than the vote. The `vote` run then learns from that teacher, and its gate does not apply.
# - `TAG`. A short word that is added to the file name and the table. Give every job its own.
#
# **In** nothing. **Out** the settings, the folder `outputs/`, and on Colab a connected Drive.
#
# **On a Slurm cluster.** The same cells are in `hybrid_grid.py`, and `run_hybrid.sbatch` puts it in the queue. A batch job can set the list of runs with the variable `HYBRID_RUNS`, and every other switch the same way, for example `HYBRID_NSIDES=96,768`. If a package is missing, this cell stops and prints the command to install it.

# %%
# Cell 1 — Setup and settings (needs a graphics card, a T4 is enough)
from __future__ import annotations

import gc, hashlib, importlib, importlib.util, json, math, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

GRADER_ORT = "1.22.0"    # the onnxruntime version the grader runs

# Install what is missing before importing it. A machine without onnxruntime gets the grader's version.
need = [p for p in ("onnx", "onnxscript", "pyarrow", "scipy") if importlib.util.find_spec(p) is None]
if importlib.util.find_spec("onnxruntime") is None:
    need.append(f"onnxruntime=={GRADER_ORT}")
if need:
    hint = ("Install them once where there is internet (on a cluster that is the login node), for example with   "
            f"uv pip install --python {sys.executable} " + " ".join(need))
    if importlib.util.find_spec("pip") is None:          # a Python set-up made by uv has no pip
        raise RuntimeError("Missing packages " + ", ".join(need) + ". This Python has no pip. " + hint)
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    if subprocess.run(pip + need, timeout=900).returncode != 0:
        # The fixed version may not exist for this Python. Take the newest one; the note below will say so.
        if subprocess.run(pip + [p.split("==")[0] for p in need], timeout=900).returncode != 0:
            raise RuntimeError("Could not install " + ", ".join(need) + ". " + hint)
    importlib.invalidate_caches()

import numpy as np
import onnxruntime
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

ON_COLAB = "google.colab" in sys.modules
DRIVE_FOLDER = Path("/content/drive/MyDrive/bonn-implicit-baseline")   # on Colab the results are saved here
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)
RUNS_LOG = OUT_DIR / "runs_hybrid.jsonl"          # one line per finished training, lines are only ever added
if ON_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    if (DRIVE_FOLDER / "outputs" / "runs_hybrid.jsonl").exists() and not RUNS_LOG.exists():
        shutil.copy2(DRIVE_FOLDER / "outputs" / "runs_hybrid.jsonl", RUNS_LOG)     # keep the table of earlier sessions

if onnxruntime.__version__ != GRADER_ORT:
    print(f"NOTE: onnxruntime {onnxruntime.__version__} is loaded, the grader runs {GRADER_ORT}. "
          "Time and operator support are then checked on another version than the grader's.")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type != "cuda":
    print("NOTE: no graphics card found. One training of 15,000 steps would take hours on a processor.")
# The processor cores this run may use. On a cluster that is the share the job was given, not the whole machine.
N_CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

# ---- What to run. One training per entry, the vote is asked only once. ----
# "vote" trains against the neighbour vote at 15.5 million places. That is the award 2 test.
# "labels" trains on the real labels at the 5,504,940 training points. That is the award 1 test.
RUNS = ["vote", "labels"]
if os.environ.get("HYBRID_RUNS"):         # a batch job can set the list without a change to this file
    RUNS = os.environ["HYBRID_RUNS"].replace(",", " ").split()
assert all(r in ("vote", "labels") for r in RUNS), RUNS

# ---- The network. Learned grids on the 12 equal-area faces of the globe, read by a small sine network ----
HEALPIX_NSIDES = (48, 192)      # cells per face side of the coarse and the fine grid. 256 is our stopping line for the fine one
N_FRAMES = 2                    # the grids are laid on the globe twice, the second time turned
CHANNELS = 12                   # numbers per grid cell
HIDDEN_DIM = 128                # numbers per layer of the small network
SIZE_WEIGHT = 0.010             # weight of the penalty that keeps the grids smooth and easy to pack

# ---- The gates, fixed before the run ----
GATE_AGREE_PCT = 95.5           # "vote" run. The file must agree with the vote at least this often, and stay under 450 s
GATE_LABELS_BACK_PCT = 80.0     # "labels" run. The file must give back at least this share of the training labels

# ---- The teacher and the places (the values of our tested runs) ----
TEACHER_POWER = 1.0             # the vote weighs a neighbour with 1 / (d + smooth)^power
TEACHER_SMOOTH_SPACINGS = 0.1   # smooth, in grid spacings. 0.1 is about 0.5 km
N_NEAR = 7_000_000              # in-between places near points, borders and rare classes
N_EVEN = 3_000_000              # in-between places spread evenly, out to 0.75 grid spacings
N_FRESH = 1_000_000             # places for the final check, never trained on
PLACES_FILE = ""                # training places from a file, [N, 2]. Its first 5,504,940 rows must be the training points
TEACHER_FILE = ""               # class shares from another teacher for the training places, [N, 11], same order

# ---- The training ----
STEPS = 15_000
BATCH = 32_768
LR = 4.5e-3                     # the learning rate of the small network at the start. The grids get 2.5 times as much
LR_END = 1.5e-4                 # the learning rate at the end, reached along a cosine curve
WEIGHT_DECAY = 1e-4             # for the small network. The grids get none
TAG = ""                        # a short word added to the file name and the table, to tell jobs apart


def _from_job(name: str, default, kind):
    """A batch job can change a setting without a change to this file, for example HYBRID_NSIDES=96,768."""
    raw = os.environ.get("HYBRID_" + name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes") if kind is bool else kind(raw)


HEALPIX_NSIDES = _from_job("NSIDES", HEALPIX_NSIDES, lambda raw: tuple(int(v) for v in raw.replace(" ", "").split(",")))
N_FRAMES = _from_job("N_FRAMES", N_FRAMES, int)
CHANNELS = _from_job("CHANNELS", CHANNELS, int)
HIDDEN_DIM = _from_job("HIDDEN_DIM", HIDDEN_DIM, int)
SIZE_WEIGHT = _from_job("SIZE_WEIGHT", SIZE_WEIGHT, float)
N_NEAR = _from_job("N_NEAR", N_NEAR, int)
N_EVEN = _from_job("N_EVEN", N_EVEN, int)
STEPS = _from_job("STEPS", STEPS, int)
BATCH = _from_job("BATCH", BATCH, int)
LR = _from_job("LR", LR, float)
TAG = _from_job("TAG", TAG, str)
PLACES_FILE = _from_job("PLACES_FILE", PLACES_FILE, str)
TEACHER_FILE = _from_job("TEACHER_FILE", TEACHER_FILE, str)
print(f"Device {DEVICE} | processor cores {N_CORES} | onnxruntime {onnxruntime.__version__} | runs {RUNS} | "
      f"grids {HEALPIX_NSIDES} x {N_FRAMES} copies, {CHANNELS} numbers per cell | steps {STEPS:,} | tag {TAG!r} | "
      f"teacher {TEACHER_FILE or 'the neighbour vote'}")

# %% [markdown]
# ## Cell 2 — Tools
#
# **What it does.** Defines the helpers that are not about the model. Loading the 5 km training grid, turning a place into x, y, z, writing a hand-in zip, and checking a zip the way the grader does.
#
# **Why it is this long.** The checks follow the grader's rules one by one, which are what the zip may hold, which operators are allowed, and the time on one processor core. They are our tested helpers, copied in so this notebook needs no second file.
#
# **In** nothing. **Out** functions, among them `load_5km_data`, `export_pytorch_to_zip`, `predict_with_zip` and `verify_submission_zip`.

# %%
# Cell 2 — Tools. Loading the data, geometry on the sphere, writing and checking a hand-in zip


import io
import random
import re
import stat
import struct
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq


# ---- Constants of the task ----


R_KM = 6371.0088                 # mean radius of the Earth in km
SPACING_KM = 5.00626             # middle distance between neighbouring training points
TOTAL_EVAL_QUERIES = 6_504_940   # the grader asks 5,504,940 training points plus 1,000,000 held-out 1 km points
BATCH_SIZE = 8192                # the grader's batch size
CPU_SAFE_S = 450.0               # our own safety line for the processor time
MAX_MODEL_BYTES = 2**31 - 1      # model.onnx must stay under 2 GiB
MAX_SUBMISSION_BYTES = 4 * 1024**3
DATA_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.data\Z")   # allowed name of the one extra weights file
# The 11 ESA WorldCover class codes. Their order is the order of the 11 output scores.
CLASS_CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype=np.uint8)
NUM_CLASSES = len(CLASS_CODES)
# Share of each class among the 5,504,940 training points.
CLASS_PRIOR = np.array(
    [0.32301, 0.07415, 0.23549, 0.09122, 0.00726, 0.16375, 0.01794, 0.04643, 0.01594, 0.00118, 0.02364],
    dtype=np.float32,
)
TRAIN_FILENAME = "worldcover_train.parquet"            # the name the starter notebook uses, so both share one download
TRAIN_GDRIVE_ID = "1cJYy7f52VWs19yz3fgNGJWWvh5hzZgb_"   # the organisers' public file of the 5 km training grid


# ---- Loading the 5 km training grid ----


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

    The file is looked for in `data_dir` and in `/content/data`. If it is nowhere, it is downloaded from the
    organisers' link. Only the training file is ever fetched.
    """
    candidates = [
        Path(data_dir) / TRAIN_FILENAME,
        Path(data_dir) / "healpix_5km_worldcover.parquet",      # the same file under an older name
        Path("/content/data") / TRAIN_FILENAME,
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


# ---- Geometry on the sphere ----


def to_xyz_f64(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Longitude and latitude in degrees to points on the unit sphere, shape [N, 3], float64.

    Why x, y, z. Straight-line distance between two such points is a true measure of how far apart they are on
    the globe, with no trouble at the poles or at the date line. Nearest-neighbour searches use it.
    """
    lo = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    la = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    cos_la = np.cos(la)
    return np.column_stack((cos_la * np.cos(lo), cos_la * np.sin(lo), np.sin(la)))


def lonlat_to_xyz_torch(coords: torch.Tensor) -> torch.Tensor:
    """The same conversion for a torch tensor [..., 2] of (longitude, latitude) in degrees. Out [..., 3]."""
    deg2rad = math.pi / 180.0
    lon = coords[..., 0] * deg2rad
    lat = coords[..., 1] * deg2rad
    cos_lat = torch.cos(lat)
    return torch.stack((cos_lat * torch.cos(lon), cos_lat * torch.sin(lon), torch.sin(lat)), dim=-1)


def make_so3_rotation(seed: int = 23) -> torch.Tensor:
    """One fixed 3 x 3 rotation matrix, the same for every run with the same seed.

    Why rotate. Notebook 03 projects the globe onto three flat maps. Without a turn, the edges and the centre
    of those maps would sit on the poles and on the equator. A fixed random turn moves them to places with no
    special meaning. Seed 23 gives the rotation our tested networks were trained with.

    How. A random 3 x 3 matrix is split into a turning part q and a stretching part r (QR). The signs of q are
    fixed so that the result does not depend on the library's sign choice, and a mirror image is flipped back
    into a true rotation (determinant +1).
    """
    gen = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=gen))
    diag_sign = torch.sign(torch.diag(r))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q = q * diag_sign.unsqueeze(0)
    if torch.det(q) < 0:
        q[:, 0] *= -1.0
    return q.to(torch.float32)


# ---- Writing a hand-in zip ----


def clamp_onnx_ir(proto: onnx.ModelProto, max_ir: int = 9) -> onnx.ModelProto:
    """Write file format version 9 at most into the model header, and refuse an operator set above 18.

    The exporter may stamp a newer format number although the model uses nothing new, so that number is simply
    lowered. The operator set is different. A model exported for a newer set may use operators in their newer
    form, and writing 18 over it would only hide that. So a set above 18 stops the run. Export with
    opset_version=18 instead.
    """
    proto.ir_version = min(int(proto.ir_version), max_ir)
    for op in proto.opset_import:
        if op.domain in ("", "ai.onnx") and op.version > 18:
            raise ValueError(f"Operator set {op.version} is above 18. Export again with opset_version=18.")
    return proto


def _check_stored_array(tensor: onnx.TensorProto, directory: Path) -> None:
    """An array kept outside model.onnx must sit in one local .data file and fit inside it (the grader's rule)."""
    if not tensor.external_data and tensor.data_location != onnx.TensorProto.EXTERNAL:
        return                                    # the array is inside model.onnx, nothing to check
    entries = {entry.key: entry.value for entry in tensor.external_data}
    if (
        tensor.data_location != onnx.TensorProto.EXTERNAL
        or len(entries) != len(tensor.external_data)
        or set(entries) - {"location", "offset", "length", "checksum"}
    ):
        raise ValueError("Outside weights carry entries the grader does not accept")
    name = entries.get("location", "")
    if not DATA_NAME.fullmatch(name):
        raise ValueError("Outside weights must point to a local .data file")
    path = directory / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != directory.resolve():
        raise ValueError("The outside weights file is missing or outside the folder")
    file_size = path.stat().st_size
    offset = entries.get("offset", "0")
    length = entries.get("length", str(file_size))
    if not (offset.isascii() and offset.isdecimal() and length.isascii() and length.isdecimal()):
        raise ValueError("Offset and length of outside weights must be whole numbers")
    start = int(offset)
    size = int(length) if "length" in entries else file_size - start
    if start > file_size or size < 0 or start + size > file_size:
        raise ValueError("A stored array reaches past the end of its weights file")


def _walk_graph_rules(graph: onnx.GraphProto, directory: Path | None = None) -> None:
    """Raise if a graph, or a graph nested inside one of its nodes, breaks one of the grader's rules.

    With `directory` given, arrays kept outside model.onnx are checked too (the folder the zip was unpacked to).
    """
    if directory is not None:
        for tensor in graph.initializer:
            _check_stored_array(tensor, directory)
    if graph.sparse_initializer:
        raise ValueError("Sparse stored arrays are not allowed")
    for node in graph.node:
        if node.domain not in ("", "ai.onnx"):
            raise ValueError(f"Operator outside the standard set ai.onnx - {node.domain} {node.op_type}")
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                _walk_graph_rules(attr.g, directory)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    _walk_graph_rules(child, directory)
            elif attr.type in (onnx.AttributeProto.TENSOR, onnx.AttributeProto.TENSORS):
                if directory is not None:
                    tensors = [attr.t] if attr.type == onnx.AttributeProto.TENSOR else attr.tensors
                    for tensor in tensors:
                        _check_stored_array(tensor, directory)
            elif attr.type in (onnx.AttributeProto.SPARSE_TENSOR, onnx.AttributeProto.SPARSE_TENSORS):
                raise ValueError("Sparse arrays inside a node are not allowed")


def check_model_rules(proto: onnx.ModelProto, directory: Path | None = None) -> dict[str, int]:
    """The grader's rules for the graph. Raise if one is broken, else return the two version numbers.

    Rules. Only standard ai.onnx operators, also inside nested graphs. No sparse arrays. No model-local
    functions and no training graph. If `directory` is given, outside weights must sit in one local .data file.
    A file that breaks one of these is rejected by the grader before it scores a single point.
    """
    _walk_graph_rules(proto.graph, None if directory is None else Path(directory))
    if proto.functions or proto.training_info:
        raise ValueError("Model-local functions and training graphs are not allowed")
    opset = max((int(op.version) for op in proto.opset_import if op.domain in ("", "ai.onnx")), default=0)
    return {"ir_version": int(proto.ir_version), "opset": opset}


def _single_file_deflate_zip(filename: str, raw_data: bytes, raw_deflate: bytes, crc32: int) -> bytes:
    """Wrap already compressed bytes into a normal zip file with one member.

    Why by hand. Python's zipfile can only compress with zlib. Zopfli makes a smaller stream in the very same
    format (Deflate), but zipfile has no way to take a finished stream. So the three parts of a zip are written
    here directly. A local header, then the data, then the directory and the end record. Any unzip tool reads
    the result as an ordinary zip.
    """
    name_b = filename.encode("ascii")
    dos_time, dos_date = 0, (1 << 5) | 1      # midnight, 1 January 1980 (a zip must carry some valid date)
    lfh = struct.pack(
        "<4sHHHHHIIIHH", b"PK\x03\x04", 20, 0, zipfile.ZIP_DEFLATED, dos_time, dos_date,
        crc32, len(raw_deflate), len(raw_data), len(name_b), 0,
    )
    cd_offset = len(lfh) + len(name_b) + len(raw_deflate)
    cdh = struct.pack(
        "<4sHHHHHHIIIHHHHHII", b"PK\x01\x02", 20, 20, 0, zipfile.ZIP_DEFLATED, dos_time, dos_date,
        crc32, len(raw_deflate), len(raw_data), len(name_b), 0, 0, 0, 0, 0o100644 << 16, 0,
    )
    eocd = struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, 1, 1, len(cdh) + len(name_b), cd_offset, 0)
    return lfh + name_b + raw_deflate + cdh + name_b + eocd


def save_onnx_zip(
    proto: onnx.ModelProto,
    out_zip: str | Path,
    use_zopfli: bool = True,
    zopfli_iters: int = 15,
) -> dict[str, Any]:
    """Check a model that fits in one file and write it as `model.onnx` inside a zip.

    In   the model, the path of the zip, and whether to try zopfli with how many passes.
    Out  a dict with the path, the size in MB (1 MB = 1,000,000 bytes, as the grader counts), the packer that
         won, and a checksum.

    If zopfli is wanted and installed, its stream is wrapped into a zip and unpacked again as a test. If zopfli
    is switched off or not installed, the normal zip compression at its strongest level is used and, in the
    second case, a note is printed. The returned `packer` says which one made the file. Any other zopfli
    failure stops the run, so a larger file can never slip through unnoticed.
    """
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    clamp_onnx_ir(proto, max_ir=9)
    check_model_rules(proto)
    onnx.checker.check_model(proto)

    raw_bytes = proto.SerializeToString()
    if not 0 < len(raw_bytes) <= MAX_MODEL_BYTES:
        raise ValueError("model.onnx must be between 1 byte and 2 GiB")
    best_bytes, packer = None, "zlib_9"

    if use_zopfli:
        try:
            import zopfli.zlib as zopfli_zlib  # type: ignore
        except ImportError:
            print("zopfli is not installed, so the normal zip compression is used (the file is larger)")
        else:
            # zopfli returns a zlib stream. Without its 2 leading and 4 trailing bytes it is plain Deflate.
            z_stream = zopfli_zlib.compress(raw_bytes, numiterations=int(zopfli_iters))
            crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF
            cand = _single_file_deflate_zip("model.onnx", raw_bytes, z_stream[2:-4], crc)
            with zipfile.ZipFile(io.BytesIO(cand), "r") as zchk:
                info = zchk.infolist()
                if len(info) != 1 or info[0].compress_type != zipfile.ZIP_DEFLATED or zchk.read("model.onnx") != raw_bytes:
                    raise RuntimeError("The zopfli zip does not give the model back")
            best_bytes, packer = cand, f"zopfli_{zopfli_iters}"

    if best_bytes is None:
        buf_zlib = io.BytesIO()
        with zipfile.ZipFile(buf_zlib, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.writestr("model.onnx", raw_bytes)
        best_bytes = buf_zlib.getvalue()

    out_zip.write_bytes(best_bytes)
    return {
        "zip_path": str(out_zip),
        "size_mb": round(len(best_bytes) / 1_000_000, 4),
        "size_bytes": len(best_bytes),
        "packer": packer,
        "md5": hashlib.md5(best_bytes).hexdigest(),
    }


def export_pytorch_to_zip(
    module: torch.nn.Module,
    out_zip: str | Path,
    use_external_data: bool = False,
    use_zopfli: bool = False,
    zopfli_iters: int = 15,
) -> dict[str, Any]:
    """Turn a PyTorch module (coords [B, 2] in, logits [B, 11] out) into a hand-in zip.

    In   the module, the path of the zip, and two switches.
         use_external_data False puts everything into model.onnx. Right for small models.
         use_external_data True moves every stored array of 1 MB or more into `model.onnx.data` next to
         model.onnx. Needed for models that carry the whole training grid.
    Out  the same kind of dict as save_onnx_zip.

    The batch size is left open (1 to 65,536 rows), because the grader sends batches of 8,192 and a shorter
    last batch. The file format number is lowered to 9 after the export.
    """
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    module = module.cpu().eval()
    dummy = torch.zeros((16, 2), dtype=torch.float32)
    batch_dim = torch.export.Dim("batch", min=1, max=65536)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        raw_onnx = tmp_dir / "raw.onnx"
        torch.onnx.export(
            module,
            (dummy,),
            str(raw_onnx),
            input_names=["coords"],
            output_names=["logits"],
            dynamic_shapes={"coords": {0: batch_dim}},
            opset_version=18,
            dynamo=True,
        )
        proto = onnx.load(str(raw_onnx), load_external_data=True)
        clamp_onnx_ir(proto, max_ir=9)

        if not use_external_data:
            return save_onnx_zip(proto, out_zip, use_zopfli=use_zopfli, zopfli_iters=zopfli_iters)

        ext_dir = tmp_dir / "ext"
        ext_dir.mkdir()
        model_p = ext_dir / "model.onnx"
        onnx.save_model(
            proto,
            str(model_p),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="model.onnx.data",
            size_threshold=1_048_576,
            convert_attribute=False,
        )
        # Read the small header back (without the weights) and run the same checks as for a one-file model.
        hdr = onnx.load(str(model_p), load_external_data=False)
        clamp_onnx_ir(hdr, max_ir=9)
        onnx.save_model(hdr, str(model_p))
        check_model_rules(hdr, directory=ext_dir)
        onnx.checker.check_model(str(model_p))

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.write(model_p, arcname="model.onnx")
            wp = ext_dir / "model.onnx.data"
            if wp.exists():
                zf.write(wp, arcname="model.onnx.data")

    raw_zip = out_zip.read_bytes()
    return {
        "zip_path": str(out_zip),
        "size_mb": round(len(raw_zip) / 1_000_000, 4),
        "size_bytes": len(raw_zip),
        "packer": "zlib_9_external",
        "md5": hashlib.md5(raw_zip).hexdigest(),
    }


# ---- Checking a hand-in zip the way the grader does ----


def _check_zip_layout(zip_path: Path) -> list[str]:
    """The grader's rules for the zip itself. Out the names of its members."""
    if not 0 < zip_path.stat().st_size <= MAX_SUBMISSION_BYTES:
        raise ValueError("The zip is empty or larger than 4 GiB")
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        names = [m.filename for m in members]
        if len(names) not in (1, 2) or len(set(names)) != len(names) or "model.onnx" not in names:
            raise ValueError("The zip must hold model.onnx and at most one .data file")
        total = 0
        for member in members:
            if member.filename != "model.onnx" and not DATA_NAME.fullmatch(member.filename):
                raise ValueError(f"Not allowed in the zip - {member.filename}")
            mode = stat.S_IFMT(member.external_attr >> 16)
            if mode not in (0, stat.S_IFREG) or member.flag_bits & 1:
                raise ValueError("Links, folders and encrypted files are not allowed in the zip")
            if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError("Zip members must be stored or deflated")
            limit = MAX_MODEL_BYTES if member.filename == "model.onnx" else MAX_SUBMISSION_BYTES
            total += member.file_size
            if not 0 < member.file_size <= limit or total > MAX_SUBMISSION_BYTES:
                raise ValueError("The unpacked files are too large")
    return names


def _check_session_signature(sess: ort.InferenceSession) -> None:
    """One float32 input `coords` [batch, 2] and one float32 output `logits` [batch, 11], nothing else."""
    inputs, outputs = sess.get_inputs(), sess.get_outputs()
    if (
        len(inputs) != 1
        or inputs[0].name != "coords"
        or inputs[0].type != "tensor(float)"
        or len(inputs[0].shape) != 2
        or inputs[0].shape[1] != 2
    ):
        raise ValueError("The model must take one float32 input named coords with shape [batch, 2]")
    if (
        len(outputs) != 1
        or outputs[0].name != "logits"
        or outputs[0].type != "tensor(float)"
        or len(outputs[0].shape) != 2
        or outputs[0].shape[1] != NUM_CLASSES
    ):
        raise ValueError(f"The model must give one float32 output named logits with shape [batch, {NUM_CLASSES}]")


def _predict_classes(sess: ort.InferenceSession, coords: np.ndarray, n_threads: int = 1) -> np.ndarray:
    """The class the model picks for every point, asked in the grader's batches of 8,192 rows in file order.

    With n_threads above 1 several batches run at the same time on separate cores. Each batch still holds the
    very same rows as in the grader's single pass, so the answers are the same and only the wait is shorter.
    """

    def run(start: int) -> np.ndarray:
        chunk = np.ascontiguousarray(coords[start : start + BATCH_SIZE], dtype=np.float32)
        logits = sess.run(["logits"], {"coords": chunk})[0]
        if logits.shape != (len(chunk), NUM_CLASSES) or not np.isfinite(logits).all():
            raise ValueError(f"Scores must be finite numbers of shape [{len(chunk)}, {NUM_CLASSES}]")
        return logits.argmax(1)

    starts = range(0, len(coords), BATCH_SIZE)
    if n_threads <= 1:
        parts = [run(s) for s in starts]
    else:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            parts = list(pool.map(run, starts))
    return np.concatenate(parts)


def predict_with_zip(zip_path: str | Path, coords_f32: np.ndarray, n_threads: int | None = None) -> np.ndarray:
    """The class a hand-in zip picks for every point, asked through onnxruntime like the grader does.

    In   the zip and coordinates [N, 2]. n_threads None uses all cores.
    Out  int64 [N], the index of the highest score per point.

    Why ask the file and not the network in PyTorch. The file is what gets handed in. Rounding of stored
    numbers and the export can change an answer here and there, so numbers we report should come from the file.
    """
    zip_path = Path(zip_path)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(tmp_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        n = n_threads if n_threads is not None else (os.cpu_count() or 1)
        pred = _predict_classes(sess, np.asarray(coords_f32, dtype=np.float32), n_threads=max(1, int(n)))
        del sess   # close the model before the temporary folder is removed
    return pred


def verify_submission_zip(
    zip_path: str | Path,
    train_coords_f32: np.ndarray | None = None,
    train_labels: np.ndarray | None = None,
    latency_iters: int = 6,
    label_check_threads: int | None = None,
    timing_coords: np.ndarray | None = None,
) -> dict[str, Any]:
    """Check a hand-in zip against the grader's rules and measure its time on one processor core.

    In   the zip. Optionally all training coordinates and labels, to count wrong training labels. Optionally
         `timing_coords`, real points to time the model on when no training coordinates are passed.
    Out  a dict with size_mb, members of the zip, ir_version, opset, domains, onnxruntime (the version that did
         this check, the grader runs GRADER_ONNXRUNTIME), proj_6m5_cpu_s (processor seconds projected to the
         grader's 6,504,940 points), under_450s_safe, and train_errors (None if not asked).

    Steps
    1. The zip may hold model.onnx and at most one .data file, stored or deflated, within the size limits.
    2. The graph may use only standard operators, no sparse arrays, no local functions, no training graph.
    3. The model opens in onnxruntime with one thread and has the right input and output.
    4. Five hard places (both poles, the date line, the equator, a lonely island) must give finite scores.
    5. Eight of the grader's batches of 8,192 real points, spread over the whole grid, are timed and projected
       to the grader's point count. Real points, because the grader asks land points and a model can be faster
       or slower on open sea. Without any real points one batch of random points is timed `latency_iters`
       times. The time is processor time, which is what the grader limits. The scores of every timed batch
       must be ordinary numbers. They are checked after the clock has stopped, so the check costs no measured
       time.
    6. If asked, every training point is sent through the model and wrong labels are counted. Never a sample,
       because a single wrong label already costs one full point in award 1.
    7. Then every real point that was passed in (training coordinates, or `timing_coords`) is asked once
       more, moved by about 1 km. The grader also asks a million places between the training points and
       rejects a file whose scores there are not ordinary numbers. There are no labels for these places, so
       only the scores are checked.
    Steps 6 and 7 may use several cores (label_check_threads, default all cores). They run after the timing,
    so they cannot disturb it.
    """
    zip_path = Path(zip_path)
    size_mb = zip_path.stat().st_size / 1_000_000
    members = _check_zip_layout(zip_path)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)
        model_path = tmp_dir / "model.onnx"
        proto = onnx.load(str(model_path), load_external_data=False)
        facts = check_model_rules(proto, directory=tmp_dir)
        domains = sorted({n.domain or "ai.onnx" for n in proto.graph.node})
        onnx.checker.check_model(str(model_path))
        del proto

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        _check_session_signature(sess)

        # Poles, date line, equator and a lonely island with no neighbour nearby.
        edge = np.array(
            [[-180.0, -90.0], [180.0, 90.0], [0.0, 0.0], [-168.03337, 53.92613], [179.999, -60.0]],
            dtype=np.float32,
        )
        edge_out = sess.run(["logits"], {"coords": edge})[0]
        if not np.isfinite(edge_out).all() or edge_out.shape != (len(edge), NUM_CLASSES):
            raise ValueError("Scores at the poles, the date line or a lonely island are not finite")

        # Time on one core. Real points if there are any (65,536 of them, spread over the whole grid), else
        # one batch of random points.
        real = train_coords_f32 if train_coords_f32 is not None else timing_coords
        if real is not None:
            sample = np.ascontiguousarray(real[:: max(1, len(real) // 65536)][:65536], dtype=np.float32)
            rounds = 1
        else:
            rng = np.random.default_rng(7)
            sample = np.column_stack(
                (rng.uniform(-180.0, 180.0, BATCH_SIZE), rng.uniform(-60.0, 78.0, BATCH_SIZE))
            ).astype(np.float32)
            rounds = max(1, int(latency_iters))
        timed_out = [sess.run(["logits"], {"coords": sample[:BATCH_SIZE]})[0]]      # warm-up, not timed
        c0 = time.process_time()
        for _ in range(rounds):
            for a in range(0, len(sample), BATCH_SIZE):
                timed_out.append(sess.run(["logits"], {"coords": sample[a : a + BATCH_SIZE]})[0])
        proj_cpu_s = (time.process_time() - c0) / rounds / len(sample) * TOTAL_EVAL_QUERIES
        # The clock has stopped. Now make sure every timed batch gave ordinary numbers.
        for out in timed_out:
            if out.ndim != 2 or out.shape[1] != NUM_CLASSES or not np.isfinite(out).all():
                raise ValueError("Scores of the timing batches are not finite")
        del timed_out

        n_threads = label_check_threads if label_check_threads is not None else (os.cpu_count() or 1)
        n_threads = max(1, int(n_threads))
        train_errors = None
        if train_coords_f32 is not None and train_labels is not None:
            pred = _predict_classes(sess, train_coords_f32, n_threads=n_threads)
            train_errors = int((pred != np.asarray(train_labels)).sum())
        if real is not None:
            # Places between the training points. Every real point once more, moved by about 1 km.
            # _predict_classes raises if any score there is not an ordinary number.
            moved = np.asarray(real, dtype=np.float32) + np.array([0.012, 0.009], dtype=np.float32)
            moved[:, 0] = np.where(moved[:, 0] > 180.0, moved[:, 0] - 360.0, moved[:, 0])
            moved[:, 1] = np.minimum(moved[:, 1], 90.0)
            _predict_classes(sess, moved, n_threads=n_threads)
            del moved

        del sess   # close the model before the temporary folder is removed

    return {
        "size_mb": round(size_mb, 4),
        "members": members,
        "ir_version": facts["ir_version"],
        "opset": facts["opset"],
        "domains": domains,
        "onnxruntime": ort.__version__,
        "proj_6m5_cpu_s": round(proj_cpu_s, 1),
        "under_450s_safe": bool(proj_cpu_s < CPU_SAFE_S),
        "train_errors": train_errors,
    }

# %% [markdown]
# ## Cell 3 — The teacher, a neighbour vote
#
# **What it does.** Three functions. `sample_gap_coords` draws places near training points, more of them near class borders and rare classes. `even_places` draws places spread evenly between the grid points. `query_vote_teacher` asks the 32 nearest training points at each place and weighs a point at distance `d` with `1 / (d + 0.5 km)`.
#
# **Why.** Between two labels a network trained on labels alone has nothing to learn from. The vote gives a target at any place. The target is the share of each of the 11 classes and not one hard label, so the network also learns where the vote is unsure. At a training point the point itself is left out of its own vote, otherwise the target would just be its label.
#
# **In** the training points. **Out** places, and the vote's class shares at them.

# %%
# Cell 3 — The teacher. In-between places and the neighbour vote


def sample_gap_coords(
    coords_deg: np.ndarray, labels: np.ndarray, n_samples: int, seed: int = 0, tree: cKDTree | None = None,
) -> np.ndarray:
    """Places near training points (50 % any point, 30 % near class borders, 20 % near rare classes), at most 0.5 spacings away."""
    rng = np.random.default_rng(seed)
    n_train = len(coords_deg)
    deg_per_km = 180.0 / (math.pi * R_KM)

    xyz = to_xyz_f64(coords_deg[:, 0], coords_deg[:, 1])
    if tree is None:                      # a tree over the same points can be passed in, to build it only once
        tree = cKDTree(xyz)
    _, nb_i = tree.query(xyz, k=9, workers=N_CORES)
    switch_frac = (labels[nb_i[:, 1:]] != labels[:, None]).mean(axis=1)
    bd_probs = 1.0 + 3.0 * switch_frac
    bd_probs /= bd_probs.sum()

    rare_idx = np.flatnonzero(np.isin(labels, [4, 6, 8, 9, 10]))
    if len(rare_idx) == 0:
        rare_idx = np.arange(n_train)

    n1, n2 = int(0.50 * n_samples), int(0.30 * n_samples)
    n3 = n_samples - n1 - n2
    c_idx = np.concatenate([
        rng.integers(0, n_train, size=n1),
        rng.choice(n_train, size=n2, p=bd_probs),
        rare_idx[rng.integers(0, len(rare_idx), size=n3)],
    ])
    scales = np.concatenate([
        np.full(n1, 0.50 * SPACING_KM),
        np.full(n2, 0.45 * SPACING_KM),
        np.full(n3, 0.35 * SPACING_KM),
    ])

    base = coords_deg[c_idx].astype(np.float64)
    ang = rng.uniform(0.0, 2.0 * math.pi, size=n_samples)
    rad_km = scales * np.sqrt(rng.uniform(0.02, 1.0, size=n_samples))
    new_lat = np.clip(base[:, 1] + rad_km * np.sin(ang) * deg_per_km, -89.9, 89.9)
    dlon = (rad_km * np.cos(ang) * deg_per_km) / np.maximum(np.cos(np.deg2rad(new_lat)), 0.05)
    new_lon = ((base[:, 0] + dlon + 180.0) % 360.0) - 180.0
    return np.column_stack((new_lon, new_lat)).astype(np.float32)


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


def even_places(coords_deg: np.ndarray, n_samples: int, seed: int, reach: float = 0.75) -> np.ndarray:
    """Places spread evenly in discs of `reach` grid spacings around random training points.

    A corner between four grid points lies 0.71 spacings from each of them, so 0.75 covers all the land between.
    """
    rng = np.random.default_rng(seed)
    base = np.asarray(coords_deg, dtype=np.float64)[rng.integers(0, len(coords_deg), n_samples)]
    ang = rng.uniform(0.0, 2.0 * math.pi, n_samples)
    rad_km = reach * SPACING_KM * np.sqrt(rng.uniform(0.0, 1.0, n_samples))     # sqrt makes the disc evenly filled
    deg_per_km = 180.0 / (math.pi * R_KM)
    new_lat = np.clip(base[:, 1] + rad_km * np.sin(ang) * deg_per_km, -89.9, 89.9)
    dlon = rad_km * np.cos(ang) * deg_per_km / np.maximum(np.cos(np.deg2rad(new_lat)), 0.05)
    new_lon = ((base[:, 0] + dlon + 180.0) % 360.0) - 180.0
    return np.column_stack((new_lon, new_lat)).astype(np.float32)

# %% [markdown]
# ## Cell 4 — The model
#
# **What it does.** Defines the 12-face network and its packed form for the file, then runs a short self-test.
#
# **The grids.** A function turns a place into a face number and a position on that face. The network reads the four cells around that position and blends them by distance. That happens for the coarse and the fine grid, and again for the turned copy.
#
# **The small network.** A gate weighs the 48 numbers that come out of the grids. They are joined with x, y, z and go through two sine layers. All layers are trained with their weights already rounded to 8 bits, so the packed file gives the same answers.
#
# **The packed form.** `HEALPix12FaceInt8Export` stores every grid number in one byte. This is what gets written to the file.
#
# **The self-test.** A tiny network learns an easy task for 80 steps and is written to a zip. The zip must give the answers of the packed network back. It takes under a minute and stops the notebook before any long work if something is broken.
#
# **In** the settings. **Out** `make_field`, the count of grid numbers per training label, and one line when the self-test has passed.

# %%
# Cell 4 — The model. Learned grids on 12 faces, read by a small sine network. Ends with a short self-test
class QATLinear(nn.Module):
    """Linear layer with symmetric INT8 weight fake-quantization during training."""
    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(out_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def quant_weight(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scale = self.weight.detach().abs().max().clamp(min=1e-6) / 127.0
        ws = (self.weight / scale).clamp(-127.0, 127.0)
        wq = ws + (torch.round(ws) - ws).detach()
        return wq * scale, torch.round(ws).to(torch.int8), scale.to(torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq, _, _ = self.quant_weight()
        return F.linear(x, wq, self.bias)


def healpix_continuous_face_uv_torch(coords: torch.Tensor, nside: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Continuous `(face, u, v)` on the 12 equal-area HEALPix faces (`u, v` in `[0, nside - 1)`)."""
    lon, lat = coords[:, 0], coords[:, 1]
    lon_m = lon - 360.0 * torch.floor(lon / 360.0)
    lon_m = torch.where(lon_m < 0.0, lon_m + 360.0, lon_m)
    lon_m = torch.where(lon_m >= 360.0, torch.zeros_like(lon_m), lon_m)
    tt = lon_m / 90.0
    tt = torch.where(tt >= 4.0, torch.zeros_like(tt), tt)

    theta = lat * (math.pi / 180.0)
    z = torch.sin(theta)
    za = torch.abs(z)
    ns_f = float(nside)

    temp1 = ns_f * (tt + 0.5)
    temp2 = ns_f * (z * 0.75)
    jp_f = torch.clamp(temp1 - temp2, min=0.0)
    jm_f = torch.clamp(temp1 + temp2, min=0.0)
    ifp = torch.floor(jp_f / ns_f).to(torch.int64)
    ifm = torch.floor(jm_f / ns_f).to(torch.int64)
    ifp_m4, ifm_m4 = torch.remainder(ifp, 4), torch.remainder(ifm, 4)
    face_eq = torch.where(ifp == ifm, ifp_m4 + 4, torch.where(ifp < ifm, ifp_m4, ifm_m4 + 8))
    u_eq = jm_f - torch.floor(jm_f / ns_f) * ns_f
    v_eq = ns_f - (jp_f - torch.floor(jp_f / ns_f) * ns_f)

    ntt = torch.clamp(torch.floor(tt).to(torch.int64), 0, 3)
    tp = tt - ntt.to(torch.float32)
    half_colat = 0.5 * (0.5 * math.pi - torch.abs(theta))
    tmp = (ns_f * math.sqrt(6.0)) * torch.sin(half_colat)
    jp_p = torch.clamp(tmp * tp, 0.0, ns_f - 1e-4)
    jm_p = torch.clamp(tmp * (1.0 - tp), 0.0, ns_f - 1e-4)
    is_north = z > 0.0
    face_pol = torch.where(is_north, ntt, ntt + 8)
    u_pol = torch.where(is_north, (ns_f - 1.0) - jm_p, jp_p)
    v_pol = torch.where(is_north, (ns_f - 1.0) - jp_p, jm_p)

    in_eq = za <= (2.0 / 3.0)
    face = torch.where(in_eq, face_eq, face_pol).clamp(0, 11)
    u = torch.clamp(torch.where(in_eq, u_eq, u_pol), 0.0, ns_f - 1.0001)
    v = torch.clamp(torch.where(in_eq, v_eq, v_pol), 0.0, ns_f - 1.0001)
    return face, u, v


class HEALPix12FaceSIRENField(nn.Module):
    """Native spherical multi-scale 12-face equal-area HEALPix grids (`nside = 48 + 192` x 2 rotations) + SE + SIREN."""

    def __init__(self, nsides=(48, 192), n_frames: int = 2, channels: int = 12, hidden_dim: int = 128, seed: int = 31):
        super().__init__()
        self.nsides = tuple(int(n) for n in nsides)
        self.n_frames = int(n_frames)
        self.channels = int(channels)
        self.w0 = 30.0
        self.register_buffer("rot_0", torch.eye(3, dtype=torch.float32))
        for fi in range(1, self.n_frames):
            self.register_buffer(f"rot_{fi}", make_so3_rotation(seed=seed + fi - 1))

        self.planes = nn.ParameterList()
        self.plane_scales = nn.ParameterList()
        gen = torch.Generator().manual_seed(seed + 50)
        for _ in range(self.n_frames):
            for ns in self.nsides:
                g = torch.empty(12 * ns * ns, self.channels)
                nn.init.uniform_(g, -0.15, 0.15, generator=gen)
                self.planes.append(nn.Parameter(g))
                self.plane_scales.append(nn.Parameter(torch.full((1, self.channels), 0.5, dtype=torch.float32)))

        fdim = self.n_frames * len(self.nsides) * self.channels
        self.se1 = QATLinear(fdim, max(16, fdim // 4))
        self.se2 = QATLinear(max(16, fdim // 4), fdim)
        self.l0 = QATLinear(3 + fdim, hidden_dim)
        self.l1 = QATLinear(hidden_dim, hidden_dim)
        with torch.no_grad():
            b0, b1 = 1.0 / (3 + fdim), math.sqrt(6.0 / hidden_dim)
            self.l0.weight.uniform_(-b0, b0); self.l0.bias.uniform_(-b0, b0)
            self.l1.weight.uniform_(-b1, b1); self.l1.bias.uniform_(-b1, b1)
        self.out = QATLinear(hidden_dim, NUM_CLASSES)

    def _sample_grid(self, gi: int, ns: int, coords_deg: torch.Tensor) -> torch.Tensor:
        face, u, v = healpix_continuous_face_uv_torch(coords_deg, ns)
        iu = torch.clamp(torch.floor(u).to(torch.int64), 0, ns - 2)
        iv = torch.clamp(torch.floor(v).to(torch.int64), 0, ns - 2)
        fu = (u - iu.to(torch.float32)).unsqueeze(-1)
        fv = (v - iv.to(torch.float32)).unsqueeze(-1)
        r0 = face * (ns * ns) + iv * ns + iu
        r1 = r0 + ns
        tab, sc = self.planes[gi], self.plane_scales[gi]
        c00, c10 = torch.tanh(tab[r0]) * sc, torch.tanh(tab[r0 + 1]) * sc
        c01, c11 = torch.tanh(tab[r1]) * sc, torch.tanh(tab[r1 + 1]) * sc
        return (1.0 - fv) * ((1.0 - fu) * c00 + fu * c10) + fv * ((1.0 - fu) * c01 + fu * c11)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        coords_f = coords.to(torch.float32)
        xyz = lonlat_to_xyz_torch(coords_f)
        feats, gi = [], 0
        for fi in range(self.n_frames):
            if fi == 0:
                c_use = coords_f
            else:
                xr = xyz @ getattr(self, f"rot_{fi}")
                lat = torch.asin(torch.clamp(xr[:, 2], -0.999999, 0.999999)) * (180.0 / math.pi)
                lon = torch.atan2(xr[:, 1], xr[:, 0]) * (180.0 / math.pi)
                c_use = torch.stack((lon, lat), dim=-1)
            for ns in self.nsides:
                feats.append(self._sample_grid(gi, ns, c_use))
                gi += 1
        pf = torch.cat(feats, dim=-1)
        gate = torch.sigmoid(self.se2(F.silu(self.se1(pf))))
        h = torch.cat((xyz, pf * (2.0 * gate)), dim=-1)
        h = torch.sin(self.w0 * self.l0(h))
        h = torch.sin(self.l1(h))
        return self.out(h)

    def compressibility_loss(self) -> torch.Tensor:
        loss = torch.tensor(0.0, device=self.planes[0].device)
        for gi, tab_raw in enumerate(self.planes):
            ns = self.nsides[gi % len(self.nsides)]
            q = torch.tanh(tab_raw.view(12, ns, ns, self.channels))
            if ns > 64:
                ri = torch.randint(0, ns - 1, (48,), device=q.device)
                qs, qn = q[:, ri, :, :], q[:, ri + 1, :, :]
                tv = (qs - qn).abs().mean() + (qs[:, :, :-1, :] - qs[:, :, 1:, :]).abs().mean()
                l1 = qs.abs().mean()
            else:
                tv = (q[:, :-1, :, :] - q[:, 1:, :, :]).abs().mean() + (q[:, :, :-1, :] - q[:, :, 1:, :]).abs().mean()
                l1 = q.abs().mean()
            loss = loss + 0.5 * tv + 0.35 * l1
        return loss / float(len(self.planes))


class HEALPix12FaceInt8Export(nn.Module):
    """Pure-ONNX INT8 export wrapper for `HEALPix12FaceSIRENField`."""

    def __init__(self, src: HEALPix12FaceSIRENField):
        super().__init__()
        src = src.eval().cpu()
        self.nsides = src.nsides
        self.n_frames = src.n_frames
        self.w0 = src.w0
        for fi in range(self.n_frames):
            self.register_buffer(f"rot_{fi}", getattr(src, f"rot_{fi}").clone())
        with torch.no_grad():
            for gi, tab in enumerate(src.planes):
                q8 = torch.round(127.0 * torch.tanh(tab)).clamp(-127, 127).to(torch.int8).contiguous()
                self.register_buffer(f"g_{gi}", q8)
                self.register_buffer(f"gsc_{gi}", (src.plane_scales[gi].detach() / 127.0).to(torch.float32))
            for nm, lin in (("se1", src.se1), ("se2", src.se2), ("l0", src.l0), ("l1", src.l1), ("out", src.out)):
                _, wi8, sc = lin.quant_weight()
                self.register_buffer(f"{nm}_w", wi8.t().contiguous())
                self.register_buffer(f"{nm}_s", sc.reshape(1, 1))
                self.register_buffer(f"{nm}_b", lin.bias.detach().to(torch.float32).reshape(1, -1))

    def _lin(self, nm: str, x: torch.Tensor) -> torch.Tensor:
        return x @ (getattr(self, f"{nm}_w").to(torch.float32) * getattr(self, f"{nm}_s")) + getattr(self, f"{nm}_b")

    def _sample(self, gi: int, ns: int, coords_deg: torch.Tensor) -> torch.Tensor:
        face, u, v = healpix_continuous_face_uv_torch(coords_deg, ns)
        iu = torch.clamp(torch.floor(u).to(torch.int64), 0, ns - 2)
        iv = torch.clamp(torch.floor(v).to(torch.int64), 0, ns - 2)
        fu = (u - iu.to(torch.float32)).unsqueeze(-1)
        fv = (v - iv.to(torch.float32)).unsqueeze(-1)
        r0 = face * (ns * ns) + iv * ns + iu
        r1 = r0 + ns
        g8, sc = getattr(self, f"g_{gi}"), getattr(self, f"gsc_{gi}")
        c00, c10 = g8[r0].to(torch.float32) * sc, g8[r0 + 1].to(torch.float32) * sc
        c01, c11 = g8[r1].to(torch.float32) * sc, g8[r1 + 1].to(torch.float32) * sc
        return (1.0 - fv) * ((1.0 - fu) * c00 + fu * c10) + fv * ((1.0 - fu) * c01 + fu * c11)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        coords_f = coords.to(torch.float32)
        xyz = lonlat_to_xyz_torch(coords_f)
        feats, gi = [], 0
        for fi in range(self.n_frames):
            if fi == 0:
                c_use = coords_f
            else:
                xr = xyz @ getattr(self, f"rot_{fi}")
                lat = torch.asin(torch.clamp(xr[:, 2], -0.999999, 0.999999)) * (180.0 / math.pi)
                lon = torch.atan2(xr[:, 1], xr[:, 0]) * (180.0 / math.pi)
                c_use = torch.stack((lon, lat), dim=-1)
            for ns in self.nsides:
                feats.append(self._sample(gi, ns, c_use))
                gi += 1
        pf = torch.cat(feats, dim=-1)
        gate = torch.sigmoid(self._lin("se2", F.silu(self._lin("se1", pf))))
        h = torch.cat((xyz, pf * (2.0 * gate)), dim=-1)
        h = torch.sin(self.w0 * self._lin("l0", h))
        h = torch.sin(self._lin("l1", h))
        return self._lin("out", h)


def make_field(nsides=HEALPIX_NSIDES, channels: int = CHANNELS, hidden_dim: int = HIDDEN_DIM) -> HEALPix12FaceSIRENField:
    """Build the network from the settings of cell 1."""
    return HEALPix12FaceSIRENField(nsides, n_frames=N_FRAMES, channels=channels, hidden_dim=hidden_dim, seed=31)


def grid_numbers_per_label(nsides=HEALPIX_NSIDES) -> float:
    """Grid numbers that lie on land, per training label. Our stopping line is 1.0."""
    land_share = 5_504_940 * SPACING_KM ** 2 / (4.0 * math.pi * R_KM ** 2)      # about 0.27 of the globe
    return sum(12 * n * n for n in nsides) * N_FRAMES * CHANNELS * land_share / 5_504_940


def self_test() -> None:
    """A tiny network must train, become a file, and the file must give the packed network's answers back."""
    torch.manual_seed(0)
    tiny = make_field(nsides=(4, 8), channels=4, hidden_dim=16)
    gen = torch.Generator().manual_seed(1)
    lon = torch.rand(2048, generator=gen) * 360.0 - 180.0
    lat = torch.rad2deg(torch.asin(torch.rand(2048, generator=gen) * 2.0 - 1.0))      # even over the globe
    pts = torch.stack((lon, lat), dim=1)
    target = (lat > 0).long()                                # an easy task, north or south
    opt = torch.optim.Adam(tiny.parameters(), lr=1e-2)
    first = last = 0.0
    for step in range(80):
        logits = tiny(pts)
        assert logits.shape == (2048, NUM_CLASSES) and bool(torch.isfinite(logits).all())
        loss = F.cross_entropy(logits, target) + 0.01 * tiny.compressibility_loss()
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss.detach())
        if step == 0:
            first = last
    assert last < 0.9 * first, (first, last)
    with torch.no_grad():
        from_net = tiny.eval()(pts).argmax(1).numpy()
    packed = HEALPix12FaceInt8Export(tiny)
    with tempfile.TemporaryDirectory() as tmp:
        tiny_zip = Path(tmp) / "tiny.zip"
        export_pytorch_to_zip(packed, tiny_zip)
        from_file = predict_with_zip(tiny_zip, pts.numpy(), n_threads=1)
    with torch.no_grad():
        from_packed = packed(pts).argmax(1).numpy()
    share = float((from_file == from_packed).mean())
    assert share >= 0.995, share
    print(f"self-test passed | loss {first:.2f} to {last:.2f} | the file gives the packed network's answer at {100 * share:.2f} % "
          f"of 2,048 places | packing to 8 bits changed {100 * float((from_packed != from_net).mean()):.2f} % of the answers")


t0 = time.perf_counter()
self_test()
print(f"Self-test took {time.perf_counter() - t0:.0f} s")
print(f"Grid numbers on land per training label {grid_numbers_per_label():.2f} (our stopping line is 1.0)")

# %% [markdown]
# ## Cell 5 — Data and targets
#
# **What it does.** Loads the 5.5 million training points, draws 10 million in-between places and asks the vote at all 15.5 million. It also draws 1 million fresh places for the final check, which are never trained on. Then it moves the training data and the real labels onto the graphics card.
#
# **Why the vote is asked in every run.** The final check compares every file with the vote at the fresh places, so all runs land in the same table.
#
# **Places and teacher from files.** With `PLACES_FILE` and `TEACHER_FILE` the training places and their class shares are read from disk. That is how a teacher built from satellite data comes in. The two files must list the same places in the same order.
#
# **In** the training file, 34 MB. It is fetched from the organisers' link if it is not in `data/`. **Out** the training tensors, the real labels, the fresh places and the vote's class at them.
#
# The vote takes about 70 s on 8 cores and about 3 minutes on 2. The cell prints its rate.

# %%
# Cell 5 — Load the data, get the places and their targets, and put the training data on the graphics card
t0 = time.perf_counter()
coords_f32, labels = load_5km_data()
N_TRAIN = len(labels)                                            # the first N_TRAIN training places are the training points
print(f"Loaded {N_TRAIN:,} training points in {time.perf_counter() - t0:.1f} s")
tree = cKDTree(to_xyz_f64(coords_f32[:, 0], coords_f32[:, 1]))
TEACHER_SMOOTH_KM = TEACHER_SMOOTH_SPACINGS * SPACING_KM


def vote(points: np.ndarray, loo: bool = False) -> np.ndarray:
    return query_vote_teacher(tree, labels, points, loo=loo, power=TEACHER_POWER, smooth_km=TEACHER_SMOOTH_KM)


t0 = time.perf_counter()
fresh = even_places(coords_f32, N_FRESH, seed=32)                 # a separate draw, never trained on
fresh_vote_cls = vote(fresh).argmax(1)
d_near = tree.query(to_xyz_f64(fresh[:, 0], fresh[:, 1]), k=1, workers=N_CORES)[0]
far = 2.0 * R_KM * np.arcsin(np.clip(0.5 * d_near, 0.0, 1.0)) > 0.5 * SPACING_KM
print(f"Fresh places farther than half a spacing from every training point {100 * far.mean():.1f} % (our tested runs had 29.5 %)")

if PLACES_FILE:                       # the training places come from a file, so they match a teacher file row by row
    x_all = np.ascontiguousarray(np.load(PLACES_FILE), dtype=np.float32)
    assert x_all.ndim == 2 and x_all.shape[1] == 2 and len(x_all) >= N_TRAIN, x_all.shape
    assert bool((x_all[:N_TRAIN] == coords_f32).all()), "the first rows of the places file must be the training points"
else:
    train_gap = np.concatenate((sample_gap_coords(coords_f32, labels, N_NEAR, seed=0, tree=tree),
                                even_places(coords_f32, N_EVEN, seed=31)))
    x_all = np.ascontiguousarray(np.concatenate((coords_f32, train_gap)), dtype=np.float32)
    del train_gap

if TEACHER_FILE:                      # learn from other class shares than the vote's. Same places, same order
    p_all = np.load(TEACHER_FILE).astype(np.float32)
    assert p_all.shape == (len(x_all), NUM_CLASSES), (p_all.shape, len(x_all))
    assert bool(np.isfinite(p_all).all()) and abs(float(p_all[:100_000].astype(np.float64).sum(axis=1).mean()) - 1.0) < 0.01
    print(f"Teacher shares loaded from {TEACHER_FILE} for {len(x_all):,} places")
else:
    p_all = np.concatenate((vote(coords_f32, loo=True), vote(x_all[N_TRAIN:]))).astype(np.float32, copy=False)
seconds = time.perf_counter() - t0
print(f"Places and targets ready in {seconds:.0f} s on {N_CORES} cores, {len(x_all):,} training places")
del d_near
tree = None                                                      # free the search tree, it is not needed any more

# Keep the training data on the graphics card when it takes under 40 percent of the card, so no step waits for a copy.
card_bytes = torch.cuda.get_device_properties(0).total_memory if DEVICE.type == "cuda" else 0
on_card = DEVICE.type == "cuda" and (x_all.nbytes + p_all.nbytes) < 0.4 * card_bytes
store = DEVICE if on_card else torch.device("cpu")
x_t = torch.from_numpy(x_all).to(store)
p_t = torch.from_numpy(p_all).to(store)
y_t = torch.from_numpy(labels.astype(np.int64)).to(store)        # the real labels, for the "labels" run
del x_all, p_all
gc.collect()
print(f"Training data, {len(x_t):,} places, is kept on {store}")

# %% [markdown]
# ## Cell 6 — Train, write the file, check, and apply the gate
#
# **What it does.** For every entry of `RUNS` it trains one network, writes the hand-in zip, and asks the finished file three things.
# - At how many of the 1 million fresh places it picks the same class as the vote.
# - How many of the 5.5 million training labels it gives back.
# - Whether it keeps the grader's rules, and how long the grader's 6.5 million points would take on one processor core.
#
# Then it prints whether the run passed its gate.
#
# **The two targets.** The `vote` run picks its places among all 15.5 million and compares the network's answer with the vote's class shares. The `labels` run picks only among the training points and compares with the real label.
#
# **The rest of the training** is the same in both and follows our tested 12-face run. The grids learn 2.5 times as fast as the small network. Every second step adds the penalty that keeps the grids smooth. From 75 % of the steps on, the weights are saved every 20 steps and averaged at the end, which is usually a little steadier than the last step alone.
#
# **In** everything above. **Out** one zip per entry in `outputs/`, and one line per entry in `outputs/runs_hybrid.jsonl`.
#
# One training takes about 7 minutes on a T4, measured on networks of this size. The cell prints the steps per second.

# %%
# Cell 6 — For every entry of RUNS, train, write the hand-in zip, ask the finished file, and apply the gate
def train_grid(model: HEALPix12FaceSIRENField, name: str) -> tuple[HEALPix12FaceSIRENField, float, float]:
    """Train one network. `name` is "vote" or "labels". Out the network on the processor, the seconds, the steps per second."""
    model = model.to(DEVICE).train()
    grid_params = list(model.planes.parameters()) + list(model.plane_scales.parameters())
    grid_ids = {id(p) for p in grid_params}
    mlp_params = [p for p in model.parameters() if id(p) not in grid_ids]
    opt = torch.optim.AdamW([
        {"params": grid_params, "lr": LR * 2.5, "weight_decay": 0.0},
        {"params": mlp_params, "lr": LR, "weight_decay": WEIGHT_DECAY},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=LR_END)
    gen = torch.Generator(device=store).manual_seed(109)
    n_pool = len(x_t) if name == "vote" else N_TRAIN          # all places, or the training points only
    swa_start = int(0.75 * STEPS)
    swa_sd, swa_n = None, 0
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, n_pool, (BATCH,), device=store, generator=gen)
        logits = model(x_t[idx].to(DEVICE, non_blocking=True))
        if name == "vote":
            pb = p_t[idx].to(DEVICE, non_blocking=True)
            fit_loss = -(pb * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        else:
            fit_loss = F.cross_entropy(logits, y_t[idx].to(DEVICE, non_blocking=True))
        loss = fit_loss
        if SIZE_WEIGHT > 0 and step % 2 == 0:
            loss = loss + SIZE_WEIGHT * model.compressibility_loss()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if step > swa_start and step % 20 == 0:
            cur = model.state_dict()
            if swa_sd is None:
                swa_sd = {k: v.detach().clone() for k, v in cur.items()}
            else:
                for k in swa_sd:
                    if swa_sd[k].is_floating_point():
                        swa_sd[k] += cur[k].detach()
            swa_n += 1
        if step % 1500 == 0 or step == STEPS:
            rate = step / (time.perf_counter() - t0)
            print(f"[{name}] step {step:6,}/{STEPS:,} | loss against the target {float(fit_loss.detach()):.4f} | {rate:.1f} steps per second")

    if swa_sd is not None and swa_n > 0:
        for k in swa_sd:
            if swa_sd[k].is_floating_point():
                swa_sd[k] /= float(swa_n)
        model.load_state_dict(swa_sd)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    return model.cpu().eval(), seconds, STEPS / seconds


def export_and_check(model: HEALPix12FaceSIRENField, name: str, train_seconds: float, steps_per_s: float) -> dict:
    """Write the hand-in zip, ask the file itself, apply the gate. Out one row, which is also added to the log of runs."""
    t0 = time.perf_counter()
    out_zip = OUT_DIR / f"hybrid_grid12_{'_'.join(str(n) for n in HEALPIX_NSIDES)}_{name}{'_' + TAG if TAG else ''}.zip"
    big = sum(p.numel() for p in model.parameters()) > 50_000_000          # a large model keeps its grids in a second file
    info = export_pytorch_to_zip(HEALPix12FaceInt8Export(model), out_zip, use_external_data=big, use_zopfli=not big, zopfli_iters=20)
    same = predict_with_zip(out_zip, fresh, n_threads=N_CORES) == fresh_vote_cls
    back = predict_with_zip(out_zip, coords_f32, n_threads=N_CORES) == labels
    audit = verify_submission_zip(out_zip, timing_coords=coords_f32, label_check_threads=N_CORES)   # timed on one core, on real training points
    assert audit["ir_version"] <= 9 and audit["opset"] <= 18, audit
    row = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target": "teacher" if (TEACHER_FILE and name == "vote") else name,
        "teacher_file": Path(TEACHER_FILE).name if TEACHER_FILE else "", "tag": TAG, "places": int(len(x_t)),
        "nsides": list(HEALPIX_NSIDES), "frames": N_FRAMES, "channels": CHANNELS, "hidden": HIDDEN_DIM,
        "steps": STEPS, "batch": BATCH, "lr": LR, "size_weight": SIZE_WEIGHT,
        "weights": sum(p.numel() for p in model.parameters()),
        "grid_numbers_per_label": round(grid_numbers_per_label(), 3),
        "size_mb": audit["size_mb"],
        "packer": info.get("packer"),
        "agree_pct": round(100 * float(same.mean()), 3),
        "agree_far_pct": round(100 * float(same[far].mean()), 3),
        "labels_back_pct": round(100 * float(back.mean()), 3),
        "wrong_labels": int((~back).sum()),
        "proj_6m5_cpu_s": audit["proj_6m5_cpu_s"],
        "under_450s_safe": audit["under_450s_safe"],
        "train_min": round(train_seconds / 60, 2),
        "steps_per_s": round(steps_per_s, 1),
        "onnxruntime": audit["onnxruntime"],
        "file": out_zip.name,
        "md5": info.get("md5"),
    }
    if name == "vote" and TEACHER_FILE:
        row["gate"] = "none, this run learns from another teacher and the upload is its test"
        row["gate_passed"] = None
    elif name == "vote":
        row["gate"] = f"agrees at {GATE_AGREE_PCT} % or more, and under 450 s"
        row["gate_passed"] = bool(row["agree_pct"] >= GATE_AGREE_PCT and audit["under_450s_safe"])
    else:
        row["gate"] = f"gives back {GATE_LABELS_BACK_PCT} % or more of the training labels"
        row["gate_passed"] = bool(row["labels_back_pct"] >= GATE_LABELS_BACK_PCT)
    row["fingerprint"] = hashlib.sha1(json.dumps(row, sort_keys=True).encode()).hexdigest()[:12]
    with open(RUNS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())
    print(f"[{name}] {out_zip.name} | {row['size_mb']:.2f} MB | agrees with the vote at {row['agree_pct']:.2f} % of {len(fresh):,} fresh places "
          f"(far out {row['agree_far_pct']:.2f} %) | training labels given back {row['labels_back_pct']:.2f} %, wrong {row['wrong_labels']:,} | "
          f"grader time {row['proj_6m5_cpu_s']:.1f} s | file and checks took {time.perf_counter() - t0:.0f} s")
    print(f"[{name}] GATE ({row['gate']}) PASSED {row['gate_passed']}")
    return row


for name in RUNS:
    torch.manual_seed(42)
    field, seconds, rate = train_grid(make_field(), name)
    export_and_check(field, name, seconds, rate)
    del field
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# %% [markdown]
# ## Cell 7 — The table of runs
#
# **What it does.** Prints every finished run from `outputs/runs_hybrid.jsonl`, newest last. Runs from earlier sessions stay in the table.
#
# **How to read it**
# - `agrees %` is the share of fresh places where the file picks the vote's class. It is not accuracy. The vote itself is right at about 0.74 of in-between points.
# - `labels back %` is the share of training labels the file returns, and `wrong` is their count. The first award squares that count, so it decides that score.
# - `per label` is the count of grid numbers on land per training label. Our stopping line is 1.0.
# - `grader s` is the processor time projected to the grader's 6.5 million points. The limit is 600 s.
#
# For comparison, our frozen 12-face file agrees with the vote at 95.70 %, a number from one earlier run, and gives 75.9 % of the training labels back, which is 1,327,637 wrong.
#
# **In** the log of runs. **Out** the table.

# %%
# Cell 7 — The table of all runs so far
rows = []
if RUNS_LOG.exists():
    rows = [json.loads(line) for line in RUNS_LOG.read_text(encoding="utf-8").splitlines() if line.strip()]
head = (f"{'target':<8}{'grids':>9}{'per label':>11}{'MB':>7}{'agrees %':>10}{'far out %':>11}{'labels back %':>15}"
        f"{'wrong':>11}{'grader s':>10}{'train min':>11}{'gate':>8}  tag")
print(head)
print("-" * len(head))
for r in rows:
    grids = "+".join(str(n) for n in r["nsides"])
    gate = {True: "passed", False: "failed"}.get(r["gate_passed"], "-")
    print(f"{r['target']:<8}{grids:>9}{r['grid_numbers_per_label']:>11.2f}{r['size_mb']:>7.2f}{r['agree_pct']:>10.2f}{r['agree_far_pct']:>11.2f}"
          f"{r['labels_back_pct']:>15.2f}{r['wrong_labels']:>11,}{r['proj_6m5_cpu_s']:>10.1f}{r['train_min']:>11.1f}"
          f"{gate:>8}  {r.get('tag', '')}")
print(f"{len(rows)} runs in {RUNS_LOG}")

# %% [markdown]
# ## Cell 8 — Save the results (Colab only)
#
# **What it does.** On Colab it copies every file in `outputs/` to the Drive folder `MyDrive/bonn-implicit-baseline/outputs` and then flushes Drive. Anywhere else it does nothing, because the results are already on disk next to the notebook.
#
# **Why.** A Colab runtime loses its disk when it stops. The flush makes sure the copy has really reached Drive before that.
#
# **In** the files in `outputs/`. **Out** the same files on Drive.

# %%
# Cell 8 — On Colab only, copy the results to Drive and flush Drive
if ON_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")                       # does nothing if Drive is already connected
    dst = DRIVE_FOLDER / "outputs"
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(OUT_DIR.glob("*")):
        if f.is_file():
            shutil.copy2(f, dst / f.name)
    print("Saved to Drive", sorted(p.name for p in dst.iterdir()))
    drive.flush_and_unmount()
    print("Drive is flushed.")
else:
    print("Not on Colab. The results are in the outputs folder next to this notebook.")

# %% [markdown]
# ## Cell 9 — Stop the runtime (Colab only)
#
# **What it does.** Releases the Colab runtime. Anywhere else it does nothing.
#
# **Why.** A forgotten runtime keeps using compute units after the work is saved. If a check in an earlier cell fails, the run stops there and this cell is not reached. Stop the runtime by hand in that case.
#
# **In** nothing. **Out** nothing.

# %%
# Cell 9 — On Colab only, stop the runtime so it does not keep running after the work is saved
if ON_COLAB:
    from google.colab import runtime
    runtime.unassign()
