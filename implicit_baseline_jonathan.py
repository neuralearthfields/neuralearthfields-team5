# %% [markdown]
# # Implicit baseline for the Neural Earth Fields task, Jonathan's version
#
# One file. A place goes in and 11 land cover scores come out. The model is a positional encoding (PE) followed by a small sine network. It stores no table and no training points.
#
# ## What this version adds to `implicit_baseline.py`
#
# Everything of the original still works with the same `BASELINE_*` switches. Four things are new, each with its own switch.
#
# 1. **Our encoder.** The kind `"sh"` is the spherical harmonics of our repo (`nef/pe.py`), degree `SH_DEGREE` = 39, so 1,600 numbers, each with mean square 1. `NET = "siren"` is our network (`nef/nets.py`), SIREN start for weights and biases, `sin(W0 x)` in every layer, an optional Gabor window. The defaults, `"sh"` with a 3 x 512 SIREN and W0 = 1, are our baseline `sh39_siren_h512x3`, here trained with the vote. The original encoder is `BASELINE_RUNS=harmonics BASELINE_NET=sine BASELINE_WIDTH=256`. A bigger variant is `BASELINE_WIDTH=768 BASELINE_DEPTH=6`.
# 2. **Held-out numbers.** By default the run keeps our evaluation split out of everything, the vote included. That is 15 % random val points and a random 10 % of all 2 x 2 degree tiles as holdout, fixed by `SPLIT_SEED` = 0, the same points as in `train.py`. The file is then scored on val, holdout and the official test file, so the numbers sit next to those in `EXPERIMENTS.md`. For a hand-in, train on all points with `BASELINE_VAL_FRAC=0 BASELINE_HOLDOUT=none`.
# 3. **A learned teacher.** `TEACHER = "learned"` replaces the vote by a small transformer. It looks at the 64 nearest training points of a place, their offsets and their labels, and gives class shares. It is trained to guess each training point from its neighbours with the point itself left out. The vote is a fixed kernel, this teacher can learn which patterns of neighbours mean what. With `TEACHER_GAP_SHARE` above 0 some of the training guesses are made with all neighbours within 1 to 3 spacings hidden, so it also learns to bridge gaps.
# 4. **A file as teacher.** `TEACHER = "zip"` takes the class shares from a hand-in zip, for example an ensemble of our models, given in `TEACHER_ZIP`. With the split on, that model must have been trained on the same split.
# 5. **A mixed teacher.** Teachers joined with a plus, for example `TEACHER = "learned+zip"`, give the weighted mean of their class shares as the target. `TEACHER_WEIGHTS` sets the weights, equal by default. The learned teacher reads the pattern of labels around a place, our ensemble is a smooth function of the place. They make different mistakes, so their mean can beat both.
#
# Before the training the run prints how often the vote, every part of the teacher and the whole teacher are right on val, holdout and test, and adds a line to `outputs/teachers.jsonl`. The teacher's number is about the ceiling of the network, because the network learns to copy its teacher. `TEACHER_ONLY = True` stops right there, which is the quick check whether a teacher is worth a training.
#
# ## Recipes
#
# Our 7-scale ensemble is the zip `ens_scales7/submission.zip` (42.7 MB, 72.86 % val). It was trained on the split this file uses by default. Copy it next to this file.
#
# ```bash
# # 1. The quick check, about 10 minutes. Prints vote, learned, zip and their mix on val, holdout and test, then stops
# BASELINE_TEACHER=learned+zip BASELINE_TEACHER_ZIP=ens_scales7.zip BASELINE_TEACHER_ONLY=1 python implicit_baseline_jonathan.py
# # 2. Our encoder trained on the mixed teacher, scored on val, holdout and test
# BASELINE_TEACHER=learned+zip BASELINE_TEACHER_ZIP=ens_scales7.zip python implicit_baseline_jonathan.py
# # 3. The same for a hand-in, on all points. No scores then, the kept-out points are trained on
# BASELINE_TEACHER=learned+zip BASELINE_TEACHER_ZIP=ens_scales7.zip BASELINE_VAL_FRAC=0 BASELINE_HOLDOUT=none python implicit_baseline_jonathan.py
# ```
#
# Each run writes one zip into `outputs/` and one line into `outputs/runs.jsonl`. Give runs with other switches their own `BASELINE_TAG`.
#
# ## The model, which is all that goes into the hand-in file
#
# ```text
#             place (longitude, latitude)
#                         |
#               x, y, z on the globe                     3 numbers
#                         |
#    +--------------------+---------------------------------------+
#    |  PE, chosen by one switch (two can be joined with a plus)  |
#    |                                                            |
#    |  wrap       sine and cosine of longitude       4 numbers   |
#    |             and latitude, as in the starter                |
#    |  direct     x, y, z as they are                3 numbers   |
#    |  harmonics  spherical harmonics, 16 degrees  256 numbers   |
#    |  waves      x, y, z plus their sine and       75 numbers   |
#    |             cosine at 12 doubling scales                   |
#    |  random     waves in 256 random directions   512 numbers   |
#    |  learned    512 waves that are trained       512 numbers   |
#    +--------------------+---------------------------------------+
#                         |
#              sine layer, 256 wide, factor 30
#                         |
#              sine layer, 256 wide  <--+
#                         |             |  shortcut (optional)
#              sine layer, 256 wide  ---+
#                         |
#              last layer, 11 scores
# ```
#
# The highest score is the class. A softmax over the 11 scores gives the class probabilities.
#
# ## The training, which is not in the hand-in file
#
# ```text
#  5.5 million labelled points
#             |
#  neighbour vote at 10 million in-between places   -->  target
#             |
#  network's answer against the target  -->  loss  -->  weights
#             |
#  check of the finished file at 1 million fresh places
# ```
#
# **Why a teacher.** The labels sit 5 km apart. A network trained on the labels alone has to guess what lies between two of them. The neighbour vote, in which the 32 nearest training points vote and a closer point counts more, gives a target at any place. In our earlier tests this lifted a network from 0.50 to 0.68 right on a thinned copy of the grid.
#
# **How to use it.** Set `RUNS` in cell 1 and run all cells. There is one training per entry, and the vote is asked only once.
#
# **What comes out.** For every entry a hand-in zip in `outputs/`, and one row in the table of cell 7.
#
# **For comparison.** The starter's own baseline, Wrap + MLP with 1.0 million weights trained on the labels, gives 63.9 % of the training labels back.
#
# The notebook reads only the training file. It needs a graphics card, a T4 is enough. One entry takes about 8 to 12 minutes in all, an estimate.

# %% [markdown]
# ## Cell 1 — Setup and settings
#
# **What it does.** Installs missing packages, picks the graphics card, and holds every switch of the notebook. A machine without `onnxruntime` gets version 1.22.0, the one the grader runs.
#
# **The switches**
# - `RUNS`. The list of positional encodings to train, one training per entry. The kinds are `"sh"` (ours), `"wrap"`, `"direct"`, `"harmonics"`, `"waves"`, `"random"` and `"learned"`. Two kinds can be joined with a plus, for example `"harmonics+waves"`.
# - `SH_DEGREE` (ours), `SH_DEGREES`, `WAVE_SCALES`, `RANDOM_DIRECTIONS`, `LEARNED_WAVES`. The size of each encoding.
# - `NET`, `WIDTH`, `DEPTH`. The network behind the encoding, `"siren"` (ours) or `"sine"` (the original).
# - `W0`, `W0_FIRST`, `GABOR`. Our network only. The sine frequency, the first layer's own one, and the Gabor window.
# - `FIRST_FACTOR`, `SHORTCUT`, `SIREN_INIT`. The original network only. `SIREN_INIT = True` starts the sine layers with the weights sine networks are designed for.
# - `VAL_FRAC`, `HOLDOUT`, `SPLIT_SEED`, `TEST_FILE`. The evaluation split of our `train.py`. `VAL_FRAC = 0` and `HOLDOUT = "none"` train on all points.
# - `TEACHER`, `TEACHER_WEIGHTS`, `TEACHER_ZIP`, `TEACHER_ONLY`, `TEACHER_*`. Which teacher or mix of teachers gives the targets, whether to stop after scoring them, and the size and training of the learned one.
# - `TAG`. A short word that is added to the file name and the table. Give every job its own, so two jobs never write the same file.
# - `SAVE_PLACES`, `TEACHER_FILE`. The first saves the places and the vote for another program. The second loads class shares from another teacher, for the same places in the same order.
# - `TEACHER_POWER`, `TEACHER_SMOOTH_SPACINGS`, `N_NEAR`, `N_EVEN`, `N_FRESH`. The neighbour vote and the places it is asked at. These are the values of our tested runs, so the agreement numbers can be set against them.
# - `STEPS`, `BATCH`, `LR`, `LR_END`, `WEIGHT_DECAY`. The training.
#
# **In** nothing. **Out** the settings, the folder `outputs/`, and on Colab a connected Drive.
#
# On Colab pick a T4 with High-RAM. Its 8 processor cores make the vote and the checks faster.
#
# **On a Slurm cluster.** The same cells are in `implicit_baseline_jonathan.py`, and `run_baseline.sbatch` puts it in the queue. A batch job can set the list of runs with the variable `BASELINE_RUNS`, and every other switch the same way, for example `BASELINE_WIDTH=512` or `BASELINE_SIREN_INIT=1`. The packages must be installed before the job starts, because a compute node may have no internet. If one is missing, this cell stops and prints the command to install it.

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
RUNS_LOG = OUT_DIR / "runs.jsonl"          # one line per finished training, lines are only ever added
if ON_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    if (DRIVE_FOLDER / "outputs" / "runs.jsonl").exists() and not RUNS_LOG.exists():
        shutil.copy2(DRIVE_FOLDER / "outputs" / "runs.jsonl", RUNS_LOG)     # keep the table of earlier sessions

if onnxruntime.__version__ != GRADER_ORT:
    print(f"NOTE: onnxruntime {onnxruntime.__version__} is loaded, the grader runs {GRADER_ORT}. "
          "Time and operator support are then checked on another version than the grader's.")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type != "cuda":
    print("NOTE: no graphics card found. One training of 15,000 steps would take hours on a processor.")
# The processor cores this run may use. On a cluster that is the share the job was given, not the whole machine.
N_CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

# ---- What to run. One training per entry, the vote is asked only once. ----
# Kinds are "sh" (ours), "wrap", "direct", "harmonics", "waves", "random" and "learned". Join two with a plus, for example "harmonics+waves".
RUNS = ["sh"]
if os.environ.get("BASELINE_RUNS"):       # a batch job can set the list without a change to this file
    RUNS = os.environ["BASELINE_RUNS"].replace(",", " ").split()

# ---- The positional encoding ----
SH_DEGREE = 39                  # "sh" (ours), highest degree L. Gives (L + 1) squared numbers per place, 1,600 for 39
SH_DEGREES = 16                 # "harmonics", number of degrees. Gives SH_DEGREES squared numbers per place
WAVE_SCALES = 12                # "waves", number of doubling scales. 12 reaches waves of about 6 km, 15 about 0.8 km
RANDOM_DIRECTIONS = 256         # "random", number of random wave directions, lengths spread over the range of "waves"
LEARNED_WAVES = 512             # "learned", number of waves whose direction, length and shift are trained with the network

# ---- The sine network ----
NET = "siren"                   # "siren" is our network (nef/nets.py), "sine" the original one of this notebook
WIDTH = 512                     # numbers per layer
DEPTH = 3                       # number of sine layers
# Only for NET = "siren"
W0 = 1.0                        # every layer computes sin(W0 x)
W0_FIRST = 0.0                  # the first layer's W0 instead, 0 means the same as W0
GABOR = 0.0                     # above 0, each sine is damped by exp(-(GABOR x)^2), a Gabor window. 1.0 is our best single model
# Only for NET = "sine"
FIRST_FACTOR = 30.0             # the first layer multiplies by this, so it can draw fast waves from slow inputs
SHORTCUT = False                # True adds each later layer's input to its output, which helps deeper networks
SIREN_INIT = False              # True starts the sine layers with the weights sine networks are designed for

# ---- The evaluation split (the one of our train.py, so the numbers can be set side by side) ----
VAL_FRAC = 0.15                 # a random share of all points, kept out of everything, the vote included
HOLDOUT = "blocks:2:0.1"        # a random 10 % of all 2 x 2 degree tiles, kept out as well. "none" for no holdout
SPLIT_SEED = 0
TEST_FILE = "data/worldcover_test.parquet"   # the official 2,655 test points. Skipped if the file is not there

# ---- The teacher ----
# "vote" (the original), "learned" (a transformer over the nearest points) or "zip" (a hand-in file). Join several with
# a plus, for example "learned+zip". Then the target is the weighted mean of their class shares, a mixed teacher.
TEACHER = "vote"
TEACHER_WEIGHTS = ""            # weights of the joined teachers in the same order, for example "0.6,0.4". Empty means equal
TEACHER_ONLY = False            # True stops after the teachers are scored at the kept-out points, without any training
TEACHER_ZIP = ""                # "zip": the hand-in zip whose class shares are the target, for example our scale ensemble
TEACHER_NEIGHBOURS = 64         # TEACHER = "learned": how many nearest training points it looks at
TEACHER_DIM = 128               # its width
TEACHER_LAYERS = 3              # its transformer layers
TEACHER_HEADS = 4
TEACHER_STEPS = 6_000
TEACHER_BATCH = 2_048
TEACHER_LR = 1e-3
TEACHER_DROP = 0.1              # in training, this share of the neighbours is hidden at random
TEACHER_GAP_SHARE = 0.0         # in training, this share of the guesses has every neighbour within 1 to 3 spacings hidden

# ---- The teacher and the places (the values of our tested runs) ----
TEACHER_POWER = 1.0             # the vote weighs a neighbour with 1 / (d + smooth)^power
TEACHER_SMOOTH_SPACINGS = 0.1   # smooth, in grid spacings. 0.1 is about 0.5 km
N_NEAR = 7_000_000              # in-between places near points, borders and rare classes
N_EVEN = 3_000_000              # in-between places spread evenly, out to 0.75 grid spacings
N_FRESH = 1_000_000             # places for the final check, never trained on

# ---- The training ----
STEPS = 15_000
BATCH = 32_768
LR = 2e-3                       # the learning rate at the start. It falls to LR_END along a cosine curve
LR_END = 1e-4
WEIGHT_DECAY = 1e-5
TAG = ""                        # a short word added to the file name and the table, to tell jobs apart


def _from_job(name: str, default, kind):
    """A batch job can change a setting without a change to this file, for example BASELINE_WIDTH=512."""
    raw = os.environ.get("BASELINE_" + name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes") if kind is bool else kind(raw)


SH_DEGREE = _from_job("SH_DEGREE", SH_DEGREE, int)
SH_DEGREES = _from_job("SH_DEGREES", SH_DEGREES, int)
WAVE_SCALES = _from_job("WAVE_SCALES", WAVE_SCALES, int)
RANDOM_DIRECTIONS = _from_job("RANDOM_DIRECTIONS", RANDOM_DIRECTIONS, int)
LEARNED_WAVES = _from_job("LEARNED_WAVES", LEARNED_WAVES, int)
NET = _from_job("NET", NET, str)
WIDTH = _from_job("WIDTH", WIDTH, int)
DEPTH = _from_job("DEPTH", DEPTH, int)
W0 = _from_job("W0", W0, float)
W0_FIRST = _from_job("W0_FIRST", W0_FIRST, float)
GABOR = _from_job("GABOR", GABOR, float)
FIRST_FACTOR = _from_job("FIRST_FACTOR", FIRST_FACTOR, float)
SHORTCUT = _from_job("SHORTCUT", SHORTCUT, bool)
SIREN_INIT = _from_job("SIREN_INIT", SIREN_INIT, bool)
STEPS = _from_job("STEPS", STEPS, int)
BATCH = _from_job("BATCH", BATCH, int)
LR = _from_job("LR", LR, float)
N_NEAR = _from_job("N_NEAR", N_NEAR, int)
N_EVEN = _from_job("N_EVEN", N_EVEN, int)
N_FRESH = _from_job("N_FRESH", N_FRESH, int)
VAL_FRAC = _from_job("VAL_FRAC", VAL_FRAC, float)
HOLDOUT = _from_job("HOLDOUT", HOLDOUT, str)
SPLIT_SEED = _from_job("SPLIT_SEED", SPLIT_SEED, int)
TEST_FILE = _from_job("TEST_FILE", TEST_FILE, str)
TEACHER = _from_job("TEACHER", TEACHER, str)
TEACHER_ZIP = _from_job("TEACHER_ZIP", TEACHER_ZIP, str)
TEACHER_WEIGHTS = _from_job("TEACHER_WEIGHTS", TEACHER_WEIGHTS, str)
TEACHER_ONLY = _from_job("TEACHER_ONLY", TEACHER_ONLY, bool)
TEACHER_NEIGHBOURS = _from_job("TEACHER_NEIGHBOURS", TEACHER_NEIGHBOURS, int)
TEACHER_DIM = _from_job("TEACHER_DIM", TEACHER_DIM, int)
TEACHER_LAYERS = _from_job("TEACHER_LAYERS", TEACHER_LAYERS, int)
TEACHER_HEADS = _from_job("TEACHER_HEADS", TEACHER_HEADS, int)
TEACHER_STEPS = _from_job("TEACHER_STEPS", TEACHER_STEPS, int)
TEACHER_BATCH = _from_job("TEACHER_BATCH", TEACHER_BATCH, int)
TEACHER_LR = _from_job("TEACHER_LR", TEACHER_LR, float)
TEACHER_DROP = _from_job("TEACHER_DROP", TEACHER_DROP, float)
TEACHER_GAP_SHARE = _from_job("TEACHER_GAP_SHARE", TEACHER_GAP_SHARE, float)
TAG = _from_job("TAG", TAG, str)
SAVE_PLACES = _from_job("SAVE_PLACES", False, bool)       # True writes the places and the vote to outputs/, for another program
TEACHER_FILE = _from_job("TEACHER_FILE", "", str)         # class shares from another teacher, for the same places in the same order
SET = _from_job("SET", "", str)                           # a word added to the names of the saved places files, for example _big
PLACES_ONLY = _from_job("PLACES_ONLY", False, bool)       # True stops after the places are saved, without any training
LABELS_ONLY = _from_job("LABELS_ONLY", False, bool)       # True trains on the real labels at the training points only, to memorise them
REGION = _from_job("REGION", "", str)                     # "k/K" trains only on strip k of K strips of longitude, for one network per strip
WEIGHT_DECAY = _from_job("WEIGHT_DECAY", WEIGHT_DECAY, float)
HARD_SHARE = _from_job("HARD_SHARE", 0.0, float)          # the share of each batch drawn from the places the network still gets wrong
HARD_FROM = _from_job("HARD_FROM", 0.25, float)           # the share of the steps after which that starts
assert NET in ("siren", "sine"), NET
TEACHER_PARTS = tuple(t.strip() for t in TEACHER.split("+"))
assert all(t in ("vote", "learned", "zip") for t in TEACHER_PARTS) and len(set(TEACHER_PARTS)) == len(TEACHER_PARTS), TEACHER
TEACHER_W = [float(w) for w in TEACHER_WEIGHTS.replace(",", " ").split()] or [1.0] * len(TEACHER_PARTS)
assert len(TEACHER_W) == len(TEACHER_PARTS) and min(TEACHER_W) >= 0 and sum(TEACHER_W) > 0, (TEACHER, TEACHER_WEIGHTS)
TEACHER_W = [w / sum(TEACHER_W) for w in TEACHER_W]
assert "zip" not in TEACHER_PARTS or Path(TEACHER_ZIP).is_file(), f"The teacher 'zip' needs a hand-in zip in TEACHER_ZIP, got {TEACHER_ZIP!r}"
assert not (TEACHER_FILE and TEACHER != "vote"), "TEACHER_FILE replaces the teacher's shares, so leave TEACHER at 'vote'"
# The first layer of the network multiplies by this. The wave encodings are divided by it, so they arrive unchanged.
FIRST_GAIN = FIRST_FACTOR if NET == "sine" else (W0_FIRST or W0)
net_note = (f"siren W0 {W0:g} first {FIRST_GAIN:g} gabor {GABOR:g}" if NET == "siren"
            else f"sine factor {FIRST_FACTOR:g} proper start {SIREN_INIT}")
print(f"Device {DEVICE} | processor cores {N_CORES} | onnxruntime {onnxruntime.__version__} | runs {RUNS} | "
      f"net {WIDTH}x{DEPTH} {net_note} | steps {STEPS:,} | teacher {TEACHER} | split {VAL_FRAC:g} / {HOLDOUT} | tag {TAG!r}")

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
         use_external_data True moves every stored array of 1 MB or more into `weights.data` next to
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
            location="weights.data",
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
            wp = ext_dir / "weights.data"
            if wp.exists():
                zf.write(wp, arcname="weights.data")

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
# ## Cell 3b — Our split and two more teachers (new in this version)
#
# **What it does.** Defines functions, nothing runs yet.
# - `split_points` gives the same train, val and holdout points as `train.py` of our repo (`nef/data.py`), fixed by `SPLIT_SEED`. `load_test_points` reads the official test file.
# - `NeighbourTeacher` is the learned teacher. For a place it takes the `TEACHER_NEIGHBOURS` nearest training points. Each one becomes a token made from its east and north offset in grid spacings and from its label. A query token reads all of them in a few transformer layers and gives the 11 scores. It never sees where on Earth the place is, only the pattern of labels around it.
# - `train_neighbour_teacher` trains it to guess every training point from its neighbours with the point itself left out. That is the same task the vote does at a training point. `neighbour_shares` then asks it at any place.
# - `zip_shares` asks a hand-in zip for its class shares, the softmax of its 11 scores.
# - In cell 5, teachers joined with a plus in `TEACHER` are mixed, as the weighted mean of their class shares.
#
# **Why.** The network learns to copy its teacher, so a better teacher is the lever. The vote weighs neighbours by distance only. The learned teacher can also use which classes sit where, for example along a river or at the edge of a town.
#
# **In** nothing. **Out** functions.

# %%
# Cell 3b — Our evaluation split, the learned teacher and the file teacher


def region_mask(coords: torch.Tensor, region: str, seed: int) -> torch.Tensor:
    """The points of the holdout, as in nef/data.py. "blocks:SIZE:FRAC" is a random FRAC of all SIZE x SIZE degree tiles."""
    if region == "none":
        return torch.zeros(len(coords), dtype=torch.bool)
    if not region.startswith("blocks:"):
        raise ValueError(f"Only 'none' and 'blocks:SIZE:FRAC' are known here, got {region!r}")
    lon, lat = coords[:, 0], coords[:, 1]
    size, frac = (float(v) for v in region.split(":")[1:])
    ncol, nrow = math.ceil(360 / size), math.ceil(180 / size)
    col = ((lon + 180) / size).long().clamp(0, ncol - 1)
    row = ((lat + 90) / size).long().clamp(0, nrow - 1)
    held = torch.rand(ncol * nrow, generator=torch.Generator().manual_seed(seed)) < frac
    return held[col * nrow + row]


def split_points(coords_f32: np.ndarray, val_frac: float, holdout: str, seed: int) -> dict[str, np.ndarray]:
    """Row numbers of train, val and holdout, drawn exactly as train.py draws them (nef/data.py, split)."""
    coords = torch.from_numpy(coords_f32)
    in_region = region_mask(coords, holdout, seed)
    rest = (~in_region).nonzero().squeeze(1)
    rest = rest[torch.randperm(len(rest), generator=torch.Generator().manual_seed(seed))]
    n_val = round(val_frac * len(coords))
    return {"train": rest[n_val:].sort().values.numpy(), "val": rest[:n_val].sort().values.numpy(),
            "holdout": in_region.nonzero().squeeze(1).numpy()}


def load_test_points(path: str) -> tuple[np.ndarray, np.ndarray] | None:
    """The official test points, (longitude, latitude) float32 [N, 2] and class index [N], or None without the file."""
    if not path or not Path(path).is_file():
        return None
    table = pq.read_table(path)
    geom = table["geometry"].combine_chunks()
    codes = table["worldcover"].to_numpy()
    idx = np.searchsorted(CLASS_CODES, codes)
    if np.any(idx >= NUM_CLASSES) or np.any(CLASS_CODES[np.minimum(idx, NUM_CLASSES - 1)] != codes):
        raise ValueError("Unknown WorldCover class code in the test file")
    coords = np.column_stack((geom.field("x").to_numpy(), geom.field("y").to_numpy())).astype(np.float32)
    return coords, idx.astype(np.uint8)


def nearest_rows(tree: cKDTree, points: np.ndarray, k: int, loo: bool, chunk: int = 262_144) -> np.ndarray:
    """Rows of the k nearest training points of every place, int32 [N, k]. loo=True leaves the place itself out."""
    out = np.empty((len(points), k), dtype=np.int32)
    for s in range(0, len(points), chunk):
        q = points[s : s + chunk]
        idx = tree.query(to_xyz_f64(q[:, 0], q[:, 1]), k=k + int(loo), workers=N_CORES)[1]
        out[s : s + len(q)] = idx[:, 1:] if loo else idx
    return out


def local_offsets(q_deg: torch.Tensor, nb_xyz: torch.Tensor) -> torch.Tensor:
    """East and north offset of each neighbour from its place, in grid spacings. q_deg [B, 2], nb_xyz [B, K, 3]. Out [B, K, 2]."""
    rad = q_deg.to(torch.float32) * (math.pi / 180.0)
    c_lon, s_lon, c_lat, s_lat = torch.cos(rad[:, 0]), torch.sin(rad[:, 0]), torch.cos(rad[:, 1]), torch.sin(rad[:, 1])
    q = torch.stack((c_lat * c_lon, c_lat * s_lon, s_lat), 1)
    east = torch.stack((-s_lon, c_lon, torch.zeros_like(c_lon)), 1)
    north = torch.stack((-s_lat * c_lon, -s_lat * s_lon, c_lat), 1)
    d = nb_xyz - q[:, None, :]
    return torch.stack(((d * east[:, None]).sum(-1), (d * north[:, None]).sum(-1)), -1) * (R_KM / SPACING_KM)


def _autocast():
    """bfloat16 on cards that have it, which makes the learned teacher about twice as fast. Else plain float32."""
    ok = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=ok)


class NeighbourTeacher(nn.Module):
    """Class scores at a place from the offsets and labels of its nearest training points."""

    FREQS = (0.25, 0.5, 1.0, 2.0)     # sine and cosine of the offsets at these many waves per grid spacing, times pi

    def __init__(self, dim: int = 128, layers: int = 3, heads: int = 4):
        super().__init__()
        self.register_buffer("freqs", torch.tensor(self.FREQS) * math.pi)
        self.geo = nn.Sequential(nn.Linear(3 + 4 * len(self.FREQS), dim), nn.GELU(), nn.Linear(dim, dim))
        self.label = nn.Embedding(NUM_CLASSES, dim)
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        block = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, NUM_CLASSES))

    def forward(self, offset: torch.Tensor, nb_label: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """offset [B, K, 2] in grid spacings, nb_label [B, K] class index, hidden [B, K] True = not seen. Out [B, 11]."""
        dist = offset.norm(dim=-1, keepdim=True)
        ang = (offset.unsqueeze(-1) * self.freqs).flatten(-2)                     # [B, K, 2 * waves]
        geo = torch.cat((offset / 4.0, dist / 4.0, torch.sin(ang), torch.cos(ang)), dim=-1)
        tokens = self.geo(geo) + self.label(nb_label)
        x = torch.cat((self.query.expand(len(tokens), -1, -1), tokens), dim=1)
        pad = torch.cat((torch.zeros_like(hidden[:, :1]), hidden), dim=1)        # the query token is always seen
        return self.out(self.blocks(x, src_key_padding_mask=pad)[:, 0])


@torch.no_grad()
def neighbour_shares(model: NeighbourTeacher, tree: cKDTree, xyz: torch.Tensor, lab: torch.Tensor, points: np.ndarray,
                     loo: bool = False, chunk: int = 262_144, batch: int = 16_384) -> np.ndarray:
    """The learned teacher's class shares at places [N, 2], float32 [N, 11]. loo=True for training points."""
    was_training = model.training
    model.eval()
    out = np.empty((len(points), NUM_CLASSES), dtype=np.float32)
    for s in range(0, len(points), chunk):
        q = np.ascontiguousarray(points[s : s + chunk], dtype=np.float32)
        rows_all = torch.from_numpy(nearest_rows(tree, q, TEACHER_NEIGHBOURS, loo)).to(DEVICE)
        q_all = torch.from_numpy(q).to(DEVICE)
        for b in range(0, len(q), batch):
            rows = rows_all[b : b + batch].long()
            with _autocast():
                logits = model(local_offsets(q_all[b : b + batch], xyz[rows]), lab[rows], torch.zeros_like(rows, dtype=torch.bool))
            out[s + b : s + b + len(rows)] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    model.train(was_training)
    return out


def train_neighbour_teacher(coords_f32: np.ndarray, labels: np.ndarray, tree: cKDTree,
                            monitor: tuple[np.ndarray, np.ndarray] | None = None):
    """Train the learned teacher to guess each training point from its neighbours, itself left out.

    `monitor` is a sample of val points whose accuracy is printed now and then. It is only watched, never used.
    Out the teacher, and the x, y, z and labels of the training points on the card, which neighbour_shares needs.
    """
    t0 = time.perf_counter()
    nb = torch.from_numpy(nearest_rows(tree, coords_f32, TEACHER_NEIGHBOURS, loo=True)).to(DEVICE)
    xyz = torch.from_numpy(to_xyz_f64(coords_f32[:, 0], coords_f32[:, 1]).astype(np.float32)).to(DEVICE)
    lab = torch.from_numpy(labels.astype(np.int64)).to(DEVICE)
    q_all = torch.from_numpy(coords_f32).to(DEVICE)
    print(f"[teacher] the {TEACHER_NEIGHBOURS} nearest of {len(labels):,} training points found in {time.perf_counter() - t0:.0f} s")
    torch.manual_seed(7)
    model = NeighbourTeacher(TEACHER_DIM, TEACHER_LAYERS, TEACHER_HEADS).to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=TEACHER_LR, weight_decay=1e-4)
    warm = max(1, min(500, TEACHER_STEPS // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, TEACHER_STEPS - warm))))
    gen = torch.Generator(device=DEVICE).manual_seed(11)
    t1 = time.perf_counter()
    for step in range(1, TEACHER_STEPS + 1):
        i = torch.randint(0, len(lab), (TEACHER_BATCH,), device=DEVICE, generator=gen)
        rows = nb[i].long()
        off = local_offsets(q_all[i], xyz[rows])
        hidden = torch.rand(rows.shape, device=DEVICE, generator=gen) < TEACHER_DROP
        if TEACHER_GAP_SHARE > 0:          # a gap: every neighbour closer than 1 to 3 spacings is hidden
            gap = torch.rand(len(i), 1, device=DEVICE, generator=gen) < TEACHER_GAP_SHARE
            radius = 1.0 + 2.0 * torch.rand(len(i), 1, device=DEVICE, generator=gen)
            hidden |= gap & (off.norm(dim=-1) < radius)
        with _autocast():
            logits = model(off, lab[rows], hidden)
        loss = F.cross_entropy(logits.float(), lab[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == TEACHER_STEPS:
            note = ""
            if monitor is not None:
                right = neighbour_shares(model, tree, xyz, lab, monitor[0]).argmax(1) == monitor[1]
                note = f" | right at {100 * float(right.mean()):.2f} % of {len(right):,} val points"
            print(f"[teacher] step {step:,}/{TEACHER_STEPS:,} | loss {float(loss.detach()):.4f}{note} | "
                  f"{step / (time.perf_counter() - t1):.1f} steps per second", flush=True)
    del nb, q_all
    return model.eval(), xyz, lab


def zip_shares(zip_path: str | Path, points: np.ndarray, loo: bool = False) -> np.ndarray:
    """Class shares of a hand-in zip at places [N, 2], the softmax of its 11 scores. `loo` is ignored, a file cannot leave a point out."""
    out = np.empty((len(points), NUM_CLASSES), dtype=np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(Path(tmp) / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        _check_session_signature(sess)

        def run(start: int) -> None:
            chunk = np.ascontiguousarray(points[start : start + BATCH_SIZE], dtype=np.float32)
            z = sess.run(["logits"], {"coords": chunk})[0].astype(np.float64)
            z = np.exp(z - z.max(axis=1, keepdims=True))
            out[start : start + len(chunk)] = z / z.sum(axis=1, keepdims=True)

        with ThreadPoolExecutor(max_workers=N_CORES) as pool:
            list(pool.map(run, range(0, len(points), BATCH_SIZE)))
        sess = None   # close the model before the temporary folder is removed
    return out

# %% [markdown]
# ## Cell 4 — The model
#
# **What it does.** Defines the positional encoding, the sine network and the two together. Then it runs a short self-test for every entry of `RUNS`.
#
# **The positional encoding.** It turns a place into a list of numbers that change at many scales. Only the kind `learned` has weights.
# - `sh`. Our spherical harmonics (`nef/pe.py`) up to degree `SH_DEGREE`, 1,600 numbers for 39, each with mean square 1 over the globe. They draw detail down to about 500 km by themselves.
# - `wrap`. Sine and cosine of longitude and latitude, 4 numbers. This is the starter's encoding.
# - `direct`. x, y, z on the globe, 3 numbers. No jump at the date line and no trouble at the poles.
# - `harmonics`. Spherical harmonics, the wave patterns that fit on a sphere. 16 degrees give 256 numbers and draw detail down to about 1,300 km. The sine layers have to sharpen the rest.
# - `waves`. x, y, z plus the sine and cosine of each at doubling scales. 12 scales reach waves of about 6 km.
# - `random`. Sine and cosine of waves in random directions, with lengths spread over the same range.
# - `learned`. Waves that start like the random ones, but their direction, length and shift are trained together with the network. They learn at a fifth of the network's learning rate.
#
# **Our network, `NET = "siren"`.** As `--net siren` of our repo. Every layer computes `sin(W0 x)`, the first one `sin(W0_FIRST x)`. Weights and biases start uniform within `1 / inputs` in the first layer and `sqrt(6 / inputs) / W0` in the others. With `GABOR` above 0 each sine is damped by `exp(-(GABOR x)^2)`, so a neuron only answers near its own place. The last layer is a plain linear one. With W0 = 1 the first layer starts almost straight, the detail comes from the 1,600 harmonics.
#
# **The original network, `NET = "sine"`.** Sine layers. The first one multiplies by `FIRST_FACTOR`, which lets it draw fast waves from slow inputs. The wave features of `waves` and `random` are already fast, so they are divided by the same factor first and arrive unchanged. With `SHORTCUT = True` each later layer adds its input to its output and halves the sum.
#
# **The self-test.** A tiny network of each kind learns an easy task for 80 steps and is written to a zip. The zip must give the network's answers back. This takes under a minute and stops the notebook before any long work if something is broken.
#
# **In** the settings. **Out** `make_field`, and one line per kind when its self-test has passed.

# %%
# Cell 4 — The model. A positional encoding without weights, then a sine network. Ends with a short self-test
PE_KINDS = ("sh", "wrap", "direct", "harmonics", "waves", "random", "learned")


class SphericalHarmonics(nn.Module):
    """Our real spherical harmonics Y_l^m for l = 0 to L, (L + 1) squared numbers, copied from nef/pe.py.

    Fully normalised associated Legendre recurrence, all orders m at once, so it stays exact in float32 up to
    high degrees and exports to ONNX with elementwise operators only. Every number has mean square 1 over the
    globe. The order is all cosine terms (m >= 0) by degree, then all sine terms (m >= 1) by degree.
    """

    def __init__(self, degree: int):
        super().__init__()
        L = int(degree)
        self.degree = L
        m = torch.arange(L + 1, dtype=torch.float64)
        c = torch.ones(L + 1, dtype=torch.float64)                    # P_m^m = c_m sin(theta)^m
        for k in range(1, L + 1):
            c[k] = c[k - 1] * math.sqrt((2 * k + 1) / (2 * k))
        a = torch.zeros(L + 1, L + 1, dtype=torch.float64)            # P_l^m = a (x P_(l-1)^m - b P_(l-2)^m), m < l
        b = torch.zeros(L + 1, L + 1, dtype=torch.float64)
        for l_deg in range(1, L + 1):
            for mm in range(l_deg):
                a[l_deg, mm] = math.sqrt((4 * l_deg * l_deg - 1) / (l_deg * l_deg - mm * mm))
                b[l_deg, mm] = math.sqrt(max(0.0, ((l_deg - 1) ** 2 - mm * mm) / (4 * (l_deg - 1) ** 2 - 1)))
        scale = torch.full((L + 1,), math.sqrt(2.0), dtype=torch.float64)
        scale[0] = 1.0                                                # m = 0 has no sqrt(2)
        idx = [l_deg * (L + 1) + mm for l_deg in range(L + 1) for mm in range(l_deg + 1)]
        idx += [(L + 1) ** 2 + l_deg * (L + 1) + mm for l_deg in range(L + 1) for mm in range(1, l_deg + 1)]
        self.register_buffer("m", m.float(), persistent=False)
        self.register_buffer("c", c.float(), persistent=False)
        self.register_buffer("a", a.float(), persistent=False)
        self.register_buffer("ab", (a * b).float(), persistent=False)
        self.register_buffer("scale", scale.float(), persistent=False)
        self.register_buffer("idx", torch.tensor(idx), persistent=False)

    @property
    def out_dim(self) -> int:
        return (self.degree + 1) ** 2

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        rad = coords * (torch.pi / 180)
        lon, lat = rad[:, 0:1], rad[:, 1:2]
        x = lat.sin()                                                 # cos(colatitude)
        s = lat.cos().clamp_min(0)                                    # sin(colatitude) >= 0
        pmm = self.c * s.pow(self.m)                                  # [B, L + 1], P_m^m
        onehot = torch.eye(self.degree + 1, device=coords.device, dtype=coords.dtype)
        prev2 = torch.zeros_like(pmm)
        prev1 = torch.zeros_like(pmm)
        rows = []
        for l_deg in range(self.degree + 1):
            cur = self.a[l_deg] * x * prev1 - self.ab[l_deg] * prev2 + onehot[l_deg] * pmm
            rows.append(cur)
            prev2, prev1 = prev1, cur
        p = torch.stack(rows, 1) * self.scale                         # [B, degree l, order m]
        mlon = lon * self.m
        cos_part = (p * mlon.cos().unsqueeze(1)).flatten(1)
        sin_part = (p * mlon.sin().unsqueeze(1)).flatten(1)
        return torch.cat((cos_part, sin_part), 1).index_select(1, self.idx)


class PositionalEncoding(nn.Module):
    """Turns places [B, 2] (longitude, latitude in degrees) into a list of numbers per place. Only the kind "learned" has weights.

    `kinds` is one name or several joined with a plus. `out_dim` is the length of the list.
    The wave features of "waves" and "random" are divided by `first_factor`, because the first layer of the
    network multiplies everything by that factor again and their waves are already fast.
    """

    def __init__(self, kinds: str, sh_degrees: int = 16, wave_scales: int = 12, random_directions: int = 256,
                 first_factor: float = 30.0, seed: int = 0, learned_waves: int = 512, sh_degree: int = 39):
        super().__init__()
        self.kinds = tuple(k.strip() for k in kinds.split("+"))
        if not all(k in PE_KINDS for k in self.kinds):
            raise ValueError(f"Unknown kind in {kinds!r}. Known kinds are {PE_KINDS}.")
        self.sh_degrees = int(sh_degrees)
        if "sh" in self.kinds:
            self.sh = SphericalHarmonics(sh_degree)
        self.wave_gain = 1.0 / float(first_factor)
        # Scale k makes waves that are 2 / 2^k sphere radii long.
        self.register_buffer("wave_freqs", math.pi * 2.0 ** torch.arange(int(wave_scales), dtype=torch.float32))
        # Random directions on the globe. Their wave lengths are spread evenly, in doublings, over the same range.
        gen = torch.Generator().manual_seed(int(seed))
        direction = F.normalize(torch.randn(int(random_directions), 3, generator=gen), dim=1)
        doublings = torch.rand(int(random_directions), generator=gen) * (int(wave_scales) - 1)
        self.register_buffer("random_freqs", direction * (math.pi * 2.0 ** doublings)[:, None])
        if "learned" in self.kinds:
            # Waves that are trained with the network. They start like the random ones and then move.
            gen2 = torch.Generator().manual_seed(int(seed) + 1)
            start_dir = F.normalize(torch.randn(int(learned_waves), 3, generator=gen2), dim=1)
            start_len = math.pi * 2.0 ** (torch.rand(int(learned_waves), generator=gen2) * (int(wave_scales) - 1))
            self.learned_freqs = nn.Parameter(start_dir * start_len[:, None])        # [waves, 3]
            self.learned_shift = nn.Parameter(torch.zeros(int(learned_waves)))
        sizes = {"sh": (int(sh_degree) + 1) ** 2, "wrap": 4, "direct": 3, "harmonics": self.sh_degrees ** 2,
                 "waves": 3 + 6 * int(wave_scales), "random": 2 * int(random_directions), "learned": int(learned_waves)}
        self.out_dim = sum(sizes[k] for k in self.kinds)

    def _harmonics(self, coords: torch.Tensor) -> torch.Tensor:
        """Real spherical harmonics up to degree sh_degrees - 1, each built from the ones before. Out [B, sh_degrees squared]."""
        lon = coords[:, 0] * (math.pi / 180.0)
        lat = coords[:, 1] * (math.pi / 180.0)
        x = torch.sin(lat)
        y = torch.cos(lat)
        c_m = [torch.ones_like(lon)]            # cos(m * lon) for every order m
        s_m = [torch.zeros_like(lon)]           # sin(m * lon)
        c1, s1 = torch.cos(lon), torch.sin(lon)
        for _ in range(1, self.sh_degrees):
            c_prev, s_prev = c_m[-1], s_m[-1]
            c_m.append(c_prev * c1 - s_prev * s1)
            s_m.append(s_prev * c1 + c_prev * s1)

        out = []
        p_mm = torch.full_like(x, 1.0 / math.sqrt(4.0 * math.pi))
        sq2 = math.sqrt(2.0)
        for m in range(self.sh_degrees):
            if m > 0:
                p_mm = -p_mm * math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * y
            if m == 0:
                out.append(p_mm)
            else:
                out.append(sq2 * p_mm * s_m[m])
                out.append(sq2 * p_mm * c_m[m])
            if m + 1 < self.sh_degrees:
                p_prev = p_mm
                p_curr = x * math.sqrt(2.0 * m + 3.0) * p_mm
                for l_deg in range(m + 1, self.sh_degrees):
                    if l_deg > m + 1:
                        a = math.sqrt((4.0 * l_deg * l_deg - 1.0) / (l_deg * l_deg - m * m))
                        b = math.sqrt(
                            ((2.0 * l_deg + 1.0) * ((l_deg - 1) ** 2 - m * m))
                            / ((2.0 * l_deg - 3.0) * (l_deg * l_deg - m * m))
                        )
                        p_next = a * x * p_curr - b * p_prev
                        p_prev, p_curr = p_curr, p_next
                    if m == 0:
                        out.append(p_curr)
                    else:
                        out.append(sq2 * p_curr * s_m[m])
                        out.append(sq2 * p_curr * c_m[m])
        return torch.stack(out, dim=-1)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        coords = coords.to(torch.float32)
        xyz = lonlat_to_xyz_torch(coords)
        parts = []
        for kind in self.kinds:
            if kind == "wrap":
                rad = coords * (math.pi / 180.0)
                parts.extend((torch.cos(rad), torch.sin(rad)))
            elif kind == "sh":
                parts.append(self.sh(coords))
            elif kind == "direct":
                parts.append(xyz)
            elif kind == "harmonics":
                parts.append(self._harmonics(coords))
            elif kind == "waves":
                ang = (xyz.unsqueeze(-1) * self.wave_freqs).flatten(1)          # [B, 3 * scales]
                parts.extend((xyz, torch.sin(ang) * self.wave_gain, torch.cos(ang) * self.wave_gain))
            elif kind == "learned":
                ang = xyz @ self.learned_freqs.T + self.learned_shift           # [B, waves]
                parts.append(torch.sin(ang) * self.wave_gain)
            else:                                                               # "random"
                ang = xyz @ self.random_freqs.T                                 # [B, directions]
                parts.extend((torch.sin(ang) * self.wave_gain, torch.cos(ang) * self.wave_gain))
        return torch.cat(parts, dim=-1)


class SineNet(nn.Module):
    """Sine layers, then one plain layer that gives the 11 scores."""

    def __init__(self, in_dim: int, width: int = 256, depth: int = 3, first_factor: float = 30.0, shortcut: bool = False,
                 siren_init: bool = False):
        super().__init__()
        self.first_factor = float(first_factor)
        self.shortcut = bool(shortcut)
        self.layers = nn.ModuleList(nn.Linear(in_dim if i == 0 else width, width) for i in range(depth))
        self.out = nn.Linear(width, NUM_CLASSES)
        if siren_init:
            # The start that sine networks are designed for. With it the signal keeps its size from layer to layer.
            with torch.no_grad():
                for i, layer in enumerate(self.layers):
                    bound = 1.0 / layer.in_features if i == 0 else math.sqrt(6.0 / layer.in_features)
                    layer.weight.uniform_(-bound, bound)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        h = torch.sin(self.first_factor * self.layers[0](feat))
        for layer in self.layers[1:]:
            y = torch.sin(layer(h))
            h = 0.5 * (h + y) if self.shortcut else y
        return self.out(h)


class SirenNet(nn.Module):
    """Our network, as --net siren in nef/nets.py with a plain linear last layer (nef/model.py)."""

    def __init__(self, in_dim: int, width: int = 512, depth: int = 3, w0: float = 1.0, w0_first: float = 0.0,
                 gabor: float = 0.0):
        super().__init__()
        self.w0s = [float(w0_first or w0)] + [float(w0)] * (depth - 1)
        self.gabor = float(gabor)
        self.layers = nn.ModuleList()
        for i in range(depth):
            d_in = in_dim if i == 0 else width
            layer = nn.Linear(d_in, width)
            bound = 1.0 / d_in if i == 0 else math.sqrt(6.0 / d_in) / self.w0s[i]
            nn.init.uniform_(layer.weight, -bound, bound)
            nn.init.uniform_(layer.bias, -bound, bound)
            self.layers.append(layer)
        self.out = nn.Linear(width, NUM_CLASSES)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        h = feat
        for w0, layer in zip(self.w0s, self.layers):
            z = layer(h)
            h = torch.sin(w0 * z)
            if self.gabor:                      # the Gabor window, a neuron answers only near z = 0
                h = h * torch.exp(-((self.gabor * z) ** 2))
        return self.out(h)


class ImplicitField(nn.Module):
    """The whole model. Places [B, 2] in, scores [B, 11] out."""

    def __init__(self, pe: PositionalEncoding, net: nn.Module):
        super().__init__()
        self.pe = pe
        self.net = net

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(self.pe(coords))


def make_field(kinds: str, width: int = WIDTH, depth: int = DEPTH) -> ImplicitField:
    """Build the model for one entry of RUNS from the settings of cell 1."""
    pe = PositionalEncoding(kinds, sh_degrees=SH_DEGREES, wave_scales=WAVE_SCALES, random_directions=RANDOM_DIRECTIONS,
                            first_factor=FIRST_GAIN, learned_waves=LEARNED_WAVES, sh_degree=SH_DEGREE)
    if NET == "siren":
        return ImplicitField(pe, SirenNet(pe.out_dim, width, depth, W0, W0_FIRST, GABOR))
    return ImplicitField(pe, SineNet(pe.out_dim, width, depth, FIRST_FACTOR, SHORTCUT, SIREN_INIT))


def self_test(kinds: str) -> None:
    """A tiny network of this kind must train, become a file, and the file must give the network's answers back."""
    torch.manual_seed(0)
    tiny = make_field(kinds, width=16)
    gen = torch.Generator().manual_seed(1)
    lon = torch.rand(2048, generator=gen) * 360.0 - 180.0
    lat = torch.rad2deg(torch.asin(torch.rand(2048, generator=gen) * 2.0 - 1.0))      # even over the globe
    pts = torch.stack((lon, lat), dim=1)
    with torch.no_grad():
        feat = tiny.pe(pts)
    assert feat.shape == (2048, tiny.pe.out_dim) and bool(torch.isfinite(feat).all()), kinds
    target = (lat > 0).long()                                # an easy task, north or south
    opt = torch.optim.Adam(tiny.net.parameters(), lr=1e-2)
    first = last = 0.0
    for step in range(80):
        loss = F.cross_entropy(tiny.net(feat), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss.detach())
        if step == 0:
            first = last
    assert last < 0.9 * first, (kinds, first, last)
    with tempfile.TemporaryDirectory() as tmp:
        tiny_zip = Path(tmp) / "tiny.zip"
        export_pytorch_to_zip(tiny, tiny_zip)
        from_file = predict_with_zip(tiny_zip, pts.numpy(), n_threads=1)
    with torch.no_grad():
        from_net = tiny(pts).argmax(1).numpy()
    share = float((from_file == from_net).mean())
    assert share >= 0.995, (kinds, share)
    print(f"self-test passed for {kinds!r} | {tiny.pe.out_dim} numbers per place | loss {first:.2f} to {last:.2f} | "
          f"the file gives the network's answer at {100 * share:.2f} % of 2,048 places")


t0 = time.perf_counter()
for kinds in RUNS:
    self_test(kinds)
print(f"All self-tests passed in {time.perf_counter() - t0:.0f} s")

# %% [markdown]
# ## Cell 5 — Data and targets
#
# **What it does.** Loads the 5.5 million training points and puts our val and holdout points aside, so the vote and every teacher see only the rest. Builds the chosen teacher and prints how often the vote and the teacher are right on val, holdout and test. Draws 10 million in-between places and asks the teacher at all of them and at the training points. It also draws 1 million fresh places for the final check, which are never trained on. Then it moves the training data onto the graphics card.
#
# **Why on the card.** Every step picks 32,768 random places. With the data on the card no step waits for a copy from main memory. The data needs about 0.8 GB.
#
# **In** the training file, 34 MB. It is fetched from the organisers' link if it is not in `data/`. **Out** the training tensors, the fresh places and the vote's class at them.
#
# The vote takes about 70 s on 8 cores and about 3 minutes on 2. The cell prints its rate.

# %%
# Cell 5 — Load the data, keep our val and holdout out, build the teacher, ask it, and put the training data on the card
t0 = time.perf_counter()
all_coords, all_labels = load_5km_data()
print(f"Loaded {len(all_labels):,} training points in {time.perf_counter() - t0:.1f} s")
parts = split_points(all_coords, VAL_FRAC, HOLDOUT, SPLIT_SEED)
coords_f32, labels = all_coords[parts["train"]], all_labels[parts["train"]]     # from here on only these are seen
EVAL = {k: (all_coords[parts[k]], all_labels[parts[k]]) for k in ("val", "holdout") if len(parts[k])}
test_points = load_test_points(TEST_FILE)
if test_points is not None:
    EVAL["test"] = test_points
del all_coords, all_labels, parts, test_points
print(f"Training points {len(labels):,} | kept out for scoring: "
      + (", ".join(f"{k} {len(y):,}" for k, (_, y) in EVAL.items()) or "nothing"))
tree = cKDTree(to_xyz_f64(coords_f32[:, 0], coords_f32[:, 1]))
TEACHER_SMOOTH_KM = TEACHER_SMOOTH_SPACINGS * SPACING_KM


def vote(points: np.ndarray, loo: bool = False) -> np.ndarray:
    return query_vote_teacher(tree, labels, points, loo=loo, power=TEACHER_POWER, smooth_km=TEACHER_SMOOTH_KM)


# The teachers. Each takes places [N, 2] and gives class shares [N, 11]. loo=True is used at the training points.
zip_label = Path(TEACHER_ZIP).parent.name if Path(TEACHER_ZIP).stem == "submission" else Path(TEACHER_ZIP).stem
teacher_used = ("labels" if LABELS_ONLY else Path(TEACHER_FILE).name if TEACHER_FILE else
                TEACHER.replace("zip", f"zip({zip_label})")
                + (" @ " + ",".join(f"{w:.2f}" for w in TEACHER_W) if len(TEACHER_PARTS) > 1 else ""))
parts_fn = {"vote": vote}
nb_teacher = nb_xyz = nb_lab = None
if "learned" in TEACHER_PARTS and not LABELS_ONLY:
    monitor = None
    if "val" in EVAL:                 # a fixed sample of val points, only to watch the training
        pick = np.random.default_rng(5).choice(len(EVAL["val"][1]), min(50_000, len(EVAL["val"][1])), replace=False)
        monitor = (EVAL["val"][0][pick], EVAL["val"][1][pick])
    t0 = time.perf_counter()
    nb_teacher, nb_xyz, nb_lab = train_neighbour_teacher(coords_f32, labels, tree, monitor)
    print(f"Learned teacher trained in {time.perf_counter() - t0:.0f} s, "
          f"{sum(p.numel() for p in nb_teacher.parameters()):,} weights")

    def _learned(points: np.ndarray, loo: bool = False, _tree=tree) -> np.ndarray:
        return neighbour_shares(nb_teacher, _tree, nb_xyz, nb_lab, points, loo=loo)
    parts_fn["learned"] = _learned
if "zip" in TEACHER_PARTS and not LABELS_ONLY:
    parts_fn["zip"] = lambda points, loo=False: zip_shares(TEACHER_ZIP, points)


def mixed_teacher(points: np.ndarray, loo: bool = False) -> np.ndarray:
    """The weighted mean of the class shares of every teacher in TEACHER."""
    out = np.zeros((len(points), NUM_CLASSES), dtype=np.float32)
    for name, w in zip(TEACHER_PARTS, TEACHER_W):
        out += np.float32(w) * parts_fn[name](points, loo=loo)
    return out


teacher = vote if LABELS_ONLY or TEACHER_PARTS == ("vote",) else mixed_teacher

# How often the vote, every part of the teacher and the teacher as a whole are right at the kept-out points.
# The network learns to copy its teacher, so the teacher's number is about the network's ceiling.
TEACHER_ACC = {}
if EVAL and not LABELS_ONLY:
    t0 = time.perf_counter()
    for k, (c, y) in EVAL.items():
        shares = {name: fn(c) for name, fn in parts_fn.items()}             # every teacher asked once per set
        for name, sh in shares.items():
            TEACHER_ACC[f"{name}_{k}_pct"] = round(100 * float((sh.argmax(1) == y).mean()), 3)
        if teacher is not vote:
            mix = sum(np.float32(w) * shares[name] for name, w in zip(TEACHER_PARTS, TEACHER_W))
            TEACHER_ACC[f"teacher_{k}_pct"] = round(100 * float((mix.argmax(1) == y).mean()), 3)
        print(f"Right at the {k} points: " + " | ".join(
            f"{name} {v:.2f} %" for name, v in ((key[: -len(f"_{k}_pct")], v) for key, v in TEACHER_ACC.items()
                                                 if key.endswith(f"_{k}_pct"))))
    print(f"The teachers were scored in {time.perf_counter() - t0:.0f} s. 'teacher' is {teacher_used}")
    with open(OUT_DIR / "teachers.jsonl", "a", encoding="utf-8") as f:      # one line per scored teacher, for the record
        f.write(json.dumps({"when": time.strftime("%Y-%m-%d %H:%M:%S"), "teacher": teacher_used, "tag": TAG,
                            "split": f"{VAL_FRAC:g}/{HOLDOUT}/{SPLIT_SEED}", "teacher_steps": TEACHER_STEPS,
                            "teacher_gap_share": TEACHER_GAP_SHARE, **TEACHER_ACC}) + "\n")
if TEACHER_ONLY:
    print("Stopping here as asked, after scoring the teachers, without a training.")
    sys.exit(0)

t0 = time.perf_counter()
if LABELS_ONLY:                       # no in-between places are needed to memorise the labels
    train_gap = np.zeros((0, 2), dtype=np.float32)
else:
    train_gap = np.concatenate((sample_gap_coords(coords_f32, labels, N_NEAR, seed=0, tree=tree),
                                even_places(coords_f32, N_EVEN, seed=31)))
fresh = even_places(coords_f32, N_FRESH, seed=32)                 # a separate draw, never trained on

if LABELS_ONLY:                       # memorise the real labels at the training points, nothing in between
    x_all = np.ascontiguousarray(coords_f32, dtype=np.float32)
    p_all = np.zeros((len(labels), NUM_CLASSES), dtype=np.float32)
    p_all[np.arange(len(labels)), labels] = 1.0          # the whole share on the true class
else:
    x_all = np.ascontiguousarray(np.concatenate((coords_f32, train_gap)), dtype=np.float32)
    p_all = np.concatenate((teacher(coords_f32, loo=True), teacher(train_gap))).astype(np.float32, copy=False)
fresh_vote_cls = teacher(fresh).argmax(1)        # the teacher's class at the fresh places (the vote's with TEACHER = "vote")
d_near = tree.query(to_xyz_f64(fresh[:, 0], fresh[:, 1]), k=1, workers=N_CORES)[0]
far = 2.0 * R_KM * np.arcsin(np.clip(0.5 * d_near, 0.0, 1.0)) > 0.5 * SPACING_KM
n_asked = len(fresh) if LABELS_ONLY else len(x_all) + len(fresh)
seconds = time.perf_counter() - t0
print(f"The teacher ({teacher_used}) answered at {n_asked:,} places in {seconds:.0f} s ({n_asked / seconds:,.0f} places per second on {N_CORES} cores)")
print(f"Fresh places farther than half a spacing from every training point {100 * far.mean():.1f} % (our tested runs had 29.5 %)")
if SAVE_PLACES:                       # hand the places and the vote to another program, for example one that builds a better teacher
    np.save(OUT_DIR / f"places_train{SET}.npy", x_all)                    # [N, 2] longitude, latitude. The training points come first
    np.save(OUT_DIR / f"vote_train{SET}.npy", p_all.astype(np.float16))   # the vote's class shares at those places
    if not SET:
        np.save(OUT_DIR / "places_fresh.npy", fresh)                      # [1,000,000, 2]
        np.save(OUT_DIR / "vote_fresh_class.npy", fresh_vote_cls.astype(np.int8))
    print(f"Saved {len(x_all):,} places and the vote to {OUT_DIR} with the name ending {SET!r}")
    if PLACES_ONLY:
        print("Stopping here as asked, without a training.")
        sys.exit(0)
if TEACHER_FILE:                      # learn from other class shares than the vote's. Same places, same order
    other = np.load(TEACHER_FILE)
    assert other.shape == p_all.shape, (other.shape, p_all.shape)
    assert bool(np.isfinite(other).all()) and abs(float(other[:100_000].astype(np.float64).sum(axis=1).mean()) - 1.0) < 0.01
    print(f"Teacher shares loaded from {TEACHER_FILE}. They pick the vote's class at "
          f"{100 * float((other.argmax(1) == p_all.argmax(1)).mean()):.2f} % of the training places.")
    p_all = other.astype(np.float32)
    del other
del train_gap, d_near
tree = None                                                      # free the search tree, it is not needed any more
teacher = nb_teacher = nb_xyz = nb_lab = None                    # and the learned teacher on the card
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()



def strip_cuts(lon: np.ndarray, n_strips: int) -> np.ndarray:
    """The n_strips - 1 longitudes that cut the training points into strips of nearly equal size, as float32.

    A point with lon < cut[0] is in strip 0, with cut[j-1] <= lon < cut[j] in strip j. Each cut lies between two
    neighbouring longitudes of the sorted points. The numbers are float32 because the joined hand-in model
    compares float32 with float32, and it must put every training point into the same strip as this code does.
    """
    s = np.sort(np.asarray(lon, dtype=np.float32))
    cuts = []
    for j in range(1, n_strips):
        i = int(round(j * len(s) / n_strips))
        while i < len(s) - 1 and not (s[i - 1] < s[i]):       # step right until two neighbours differ
            i += 1
        lo, hi = np.float32(s[i - 1]), np.float32(s[i])
        mid = np.float32((np.float64(lo) + np.float64(hi)) / 2.0)
        if not (lo < mid <= hi):                               # the two are neighbouring floats, take the upper one
            mid = hi
        cuts.append(mid)
    cuts = np.asarray(cuts, dtype=np.float32)
    assert len(cuts) == n_strips - 1 and bool(np.all(np.diff(cuts) > 0)), cuts
    return cuts


REGION_ROWS = None                    # the rows of the training file this run answers for. None means all of them
if REGION:
    assert LABELS_ONLY, "BASELINE_REGION needs BASELINE_LABELS_ONLY=1"
    reg_k, reg_n = (int(v) for v in REGION.split("/"))
    assert 0 <= reg_k < reg_n, REGION
    cuts = strip_cuts(coords_f32[:, 0], reg_n)
    strip_of = np.searchsorted(cuts, coords_f32[:, 0], side="right")       # how many cuts lie at or below the longitude
    REGION_ROWS = np.flatnonzero(strip_of == reg_k)
    x_all, p_all = x_all[REGION_ROWS], p_all[REGION_ROWS]
    cuts_file = OUT_DIR / f"strips_{reg_n}.json"
    cuts_tmp = OUT_DIR / f"strips_{reg_n}.json.{reg_k}.{os.getpid()}.part"
    cuts_tmp.write_text(json.dumps({"n_strips": reg_n, "cuts": [float(c) for c in cuts],
                                    "points_per_strip": np.bincount(strip_of, minlength=reg_n).tolist()}), encoding="utf-8")
    os.replace(cuts_tmp, cuts_file)                            # every job of the set writes the same numbers
    west = "-180" if reg_k == 0 else f"{float(cuts[reg_k - 1]):.4f}"
    east = "180" if reg_k == reg_n - 1 else f"{float(cuts[reg_k]):.4f}"
    print(f"Strip {reg_k} of {reg_n}, longitude {west} to {east}, {len(REGION_ROWS):,} training points. The cuts are in {cuts_file}")

# Keep the training data on the graphics card when it takes under 40 percent of the card, so no step waits for a copy.
card_bytes = torch.cuda.get_device_properties(0).total_memory if DEVICE.type == "cuda" else 0
on_card = DEVICE.type == "cuda" and (x_all.nbytes + p_all.nbytes) < 0.4 * card_bytes
store = DEVICE if on_card else torch.device("cpu")
x_t = torch.from_numpy(x_all).to(store)
p_t = torch.from_numpy(p_all).to(store)
del x_all, p_all
gc.collect()
print(f"Training data, {len(x_t):,} places, is kept on {store}")

# %% [markdown]
# ## Cell 6 — Train, write the file, check
#
# **What it does.** For every entry of `RUNS` it trains one network against the vote and writes the hand-in zip. Then it asks the finished file three things.
# - At how many of the 1 million fresh places it picks the same class as the vote.
# - How many of the 5.5 million training labels it gives back.
# - Whether it keeps the grader's rules, and how long the grader's 6.5 million points would take on one processor core.
#
# **Why ask the file.** The file is what gets handed in. The export can change an answer here and there, so the numbers come from the file and not from the network in memory.
#
# **The loss.** Cross-entropy against the teacher's class shares. An encoding without weights runs without gradient.
#
# **In** everything above. **Out** one zip per entry in `outputs/`, and one line per entry in `outputs/runs.jsonl`.
#
# One training takes about 4 to 6 minutes on a T4, an estimate. The cell prints the steps per second.

# %%
# Cell 6 — For every entry of RUNS, train against the vote, write the hand-in zip, and ask the finished file
@torch.no_grad()
def wrong_places(model: ImplicitField) -> torch.Tensor:
    """The rows of the training data where the network's top class is not the target's top class."""
    found = []
    for a in range(0, len(x_t), 262_144):
        xb = x_t[a:a + 262_144].to(DEVICE)
        miss = model.net(model.pe(xb)).argmax(1) != p_t[a:a + 262_144].to(DEVICE).argmax(1)
        found.append(torch.nonzero(miss).flatten() + a)
    return torch.cat(found).to(store)


def train_field(model: ImplicitField, name: str) -> tuple[ImplicitField, float, float]:
    """Train one network against the vote. Out the network on the processor, the seconds, and the steps per second."""
    model = model.to(DEVICE).train()
    pe_params = list(model.pe.parameters())                 # empty, except for the kind "learned"
    groups = [{"params": list(model.net.parameters()), "lr": LR, "weight_decay": WEIGHT_DECAY}]
    if pe_params:
        groups.append({"params": pe_params, "lr": 0.2 * LR, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=LR_END)
    gen = torch.Generator(device=store).manual_seed(109)
    hard_idx, n_wrong = None, -1                            # the places still wrong, looked up again every 100 steps
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, len(x_t), (BATCH,), device=store, generator=gen)
        if HARD_SHARE > 0 and step > HARD_FROM * STEPS:
            if hard_idx is None or step % 100 == 0:
                hard_idx = wrong_places(model)
                n_wrong = int(len(hard_idx))
            if n_wrong > 0:                                 # part of the batch comes from the places still wrong
                n_hard = min(int(HARD_SHARE * BATCH), 256 * n_wrong, BATCH)
                pick = torch.randint(0, n_wrong, (n_hard,), device=store, generator=gen)
                idx[:n_hard] = hard_idx[pick]
        xb = x_t[idx].to(DEVICE, non_blocking=True)
        pb = p_t[idx].to(DEVICE, non_blocking=True)
        if pe_params:
            feat = model.pe(xb)
        else:
            with torch.no_grad():                           # this encoding has no weights
                feat = model.pe(xb)
        logits = model.net(feat)
        loss = -(pb * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 1500 == 0 or step == STEPS:
            rate = step / (time.perf_counter() - t0)
            still = f" | still wrong {n_wrong:,} of {len(x_t):,}" if n_wrong >= 0 else ""
            print(f"[{name}] step {step:6,}/{STEPS:,} | loss against the target {float(loss.detach()):.4f} | {rate:.1f} steps per second{still}", flush=True)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    return model.cpu().eval(), seconds, STEPS / seconds


def export_and_check(model: ImplicitField, name: str, train_seconds: float, steps_per_s: float) -> dict:
    """Write the hand-in zip, then ask the file itself. Out one row, which is also added to the log of runs."""
    t0 = time.perf_counter()
    extra = "".join((f"_{NET}" if NET != "siren" else "", f"_gabor{GABOR:g}" if NET == "siren" and GABOR else "",
                     f"_{TEACHER.replace('+', '_')}" if TEACHER != "vote" else "", "_all" if not EVAL else ""))
    out_zip = OUT_DIR / f"implicit_{name.replace('+', '_')}_{WIDTH}x{DEPTH}{extra}{'_' + TAG if TAG else ''}.zip"
    info = export_pytorch_to_zip(model, out_zip, use_external_data=False, use_zopfli=False)
    same = predict_with_zip(out_zip, fresh, n_threads=N_CORES) == fresh_vote_cls
    held = {f"{k}_pct": round(100 * float((predict_with_zip(out_zip, c, n_threads=N_CORES) == y).mean()), 3)
            for k, (c, y) in EVAL.items()}           # the file, scored at our kept-out points
    if REGION_ROWS is None:
        back = predict_with_zip(out_zip, coords_f32, n_threads=N_CORES) == labels
    else:                                                    # a network for one strip is asked about its own strip only
        back = predict_with_zip(out_zip, coords_f32[REGION_ROWS], n_threads=N_CORES) == labels[REGION_ROWS]
    audit = verify_submission_zip(out_zip, timing_coords=coords_f32 if REGION_ROWS is None else coords_f32[REGION_ROWS], label_check_threads=N_CORES)   # timed on one core, on real training points
    assert audit["ir_version"] <= 9 and audit["opset"] <= 18, audit
    row = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pe": name, "width": WIDTH, "depth": DEPTH, "shortcut": SHORTCUT, "first_factor": FIRST_FACTOR,
        "siren_init": SIREN_INIT, "tag": TAG, "teacher": teacher_used,
        "net": NET, "w0": W0, "w0_first": W0_FIRST, "gabor": GABOR, "sh_degree": SH_DEGREE,
        "split": f"{VAL_FRAC:g}/{HOLDOUT}/{SPLIT_SEED}" if EVAL else "all points",
        **held, **TEACHER_ACC,
        "region": REGION, "labels_only": LABELS_ONLY, "hard_share": HARD_SHARE, "weight_decay": WEIGHT_DECAY,
        "learned_waves": LEARNED_WAVES,
        "sh_degrees": SH_DEGREES, "wave_scales": WAVE_SCALES, "random_directions": RANDOM_DIRECTIONS,
        "steps": STEPS, "batch": BATCH, "lr": LR,
        "pe_numbers": model.pe.out_dim,
        "weights": sum(p.numel() for p in model.parameters()),
        "size_mb": audit["size_mb"],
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
    row["fingerprint"] = hashlib.sha1(json.dumps(row, sort_keys=True).encode()).hexdigest()[:12]
    with open(RUNS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if held:
        print(f"[{name}] right at the kept-out points: " + " | ".join(f"{k[:-4]} {v:.2f} %" for k, v in held.items()))
    print(f"[{name}] {out_zip.name} | {row['size_mb']:.2f} MB | agrees with the teacher at {row['agree_pct']:.2f} % of {len(fresh):,} fresh places "
          f"(far out {row['agree_far_pct']:.2f} %) | training labels given back {row['labels_back_pct']:.2f} %, wrong {row['wrong_labels']:,} of {len(back):,} | "
          f"grader time {row['proj_6m5_cpu_s']:.1f} s | file and checks took {time.perf_counter() - t0:.0f} s")
    if not audit["under_450s_safe"]:
        print(f"[{name}] NOTE: the projected time is over our safety line of 450 s. The grader's limit is 600 s.")
    return row


for name in RUNS:
    torch.manual_seed(42)
    field, seconds, rate = train_field(make_field(name), name)
    export_and_check(field, name, seconds, rate)
    del field
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# %% [markdown]
# ## Cell 7 — The table of runs
#
# **What it does.** Prints every finished run from `outputs/runs.jsonl`. Runs scored on our kept-out points come first, best val first, then the others, best agreement first. Runs from earlier sessions stay in the table.
#
# **How to read it**
# - `val %`, `holdout %`, `test %` are the share of right answers of the file at our kept-out points, the numbers of `EXPERIMENTS.md`. Our baseline `sh39_siren_h512x3` trained on labels gives about 72.2 % val, 67.3 % holdout, 73.2 % test, a 15-nearest-neighbour vote about 72.1 % val.
# - `agrees %` is the share of fresh places where the file picks the teacher's class. It is not accuracy. The vote itself is right at about 0.74 of in-between points.
# - `far out %` is the same for places farther than half a grid spacing from every training point.
# - `labels back %` is the share of training labels the file returns. The starter's Wrap + MLP returns 63.9 %.
# - `grader s` is the processor time projected to the grader's 6.5 million points. The limit is 600 s.
#
# For comparison, our networks that read learned grids agree with the vote at 95.2 to 95.7 %, with files of 3.4 to 4.4 MB.
#
# **In** the log of runs. **Out** the table.

# %%
# Cell 7 — The table of all runs so far, best agreement first
rows = []
if RUNS_LOG.exists():
    rows = [json.loads(line) for line in RUNS_LOG.read_text(encoding="utf-8").splitlines() if line.strip()]
rows.sort(key=lambda r: (r.get("val_pct") is None, -(r.get("val_pct") or r["agree_pct"])))
head = (f"{'PE':<18}{'net':>14}{'steps':>8}{'numbers':>9}{'weights':>11}{'MB':>7}{'val %':>8}{'holdout %':>11}{'test %':>8}"
        f"{'agrees %':>10}{'far out %':>11}{'labels back %':>15}{'grader s':>10}{'train min':>11}  tag")
print(head)
print("-" * len(head))
for r in rows:
    net = f"{r.get('net', 'sine')} {r['width']}x{r['depth']}"
    scores = "".join(f"{r[k]:>{w}.2f}" if r.get(k) is not None else f"{'-':>{w}}"
                     for k, w in (("val_pct", 8), ("holdout_pct", 11), ("test_pct", 8)))
    print(f"{r['pe']:<18}{net:>14}{r['steps']:>8,}{r['pe_numbers']:>9,}{r['weights']:>11,}{r['size_mb']:>7.2f}{scores}{r['agree_pct']:>10.2f}"
          f"{r['agree_far_pct']:>11.2f}{r['labels_back_pct']:>15.2f}{r['proj_6m5_cpu_s']:>10.1f}{r['train_min']:>11.1f}"
          f"  {r.get('tag', '')}{' gabor ' + format(r['gabor'], 'g') if r.get('gabor') else ''}"
          f"{' proper start' if r.get('siren_init') and r.get('net', 'sine') == 'sine' else ''}"
          f"{'' if r.get('teacher', 'vote') == 'vote' else ' teacher ' + r['teacher']}")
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
