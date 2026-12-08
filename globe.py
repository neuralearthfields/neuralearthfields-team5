"""Rotating-globe GIF of the WorldCover training points in their class colours.

--model RUN colours the same 5.5M locations by a trained model's prediction instead of the
label: RUN is outputs/<run> (model.pt) or an ensemble directory (ensemble.json from ensemble.py).

Orthographic projection; each pixel takes the most frequent class of the points that
fall into it, everything without a point (ocean, space) is transparent.
--back ALPHA also shows the far side of the globe (mirrored, as seen through it) where the
near side has no land: in a .webp/.png with real alpha, in a .gif (1-bit transparency)
as an ordered dither that covers an ALPHA fraction of its pixels.

Usage:
    uv run python globe.py                                   # outputs/globe/globe.gif
    uv run python globe.py --size 800 --frames 120 --tilt 20 --out outputs/globe/globe.gif
    uv run python globe.py --back 0.3                        # far side shows through (dithered)
    uv run python globe.py --back 0.3 --out outputs/globe/globe.webp   # real alpha
    sbatch -p mlgpu_medium -A ag_igg_roscher --gres=gpu:1 --mem=64G -t 20 -o logs/%x_%j.out -J globe \
        --wrap "uv run --frozen --no-sync python globe.py --model outputs/ens_scales7 --back 0.3 \
                --out outputs/globe/ens_scales7_back.gif"                 # model: run on a GPU node
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate import WORLDCOVER
from nef.data import NUM_CLASSES, load
from nef.model import Ensemble, load_model, predict


def bayer(n):
    """Ordered-dither thresholds in (0, 1), an n x n matrix (n a power of 2)."""
    m = np.zeros((1, 1))
    while len(m) < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / m.size


def load_any(run_dir, device):
    """A run (model.pt) or an ensemble directory (ensemble.json: members in outputs/)."""
    run_dir = Path(run_dir)
    if (run_dir / "model.pt").exists():
        return load_model(run_dir, device)[0]
    names = json.loads((run_dir / "ensemble.json").read_text())["members"]
    members = [load_model(Path("outputs") / n, device) for n in names]
    ovr = [s.get("ovr_class") for _, s in members]
    classes = None if all(c is None for c in ovr) else ovr
    return Ensemble([m for m, _ in members], classes).to(device).eval()


def render(sin_lat, cos_lat, sin_lon, cos_lon, cls, lon0, lat0, size, radius, side=1):
    """Class image [size, size]: 0 = no point, k + 1 = class k. side=-1: the far hemisphere."""
    s0, c0 = np.sin(np.deg2rad(lon0)), np.cos(np.deg2rad(lon0))
    sin_d = sin_lon * c0 - cos_lon * s0  # sin(lon - lon0)
    cos_d = cos_lon * c0 + sin_lon * s0  # cos(lon - lon0)
    sp, cp = np.sin(np.deg2rad(lat0)), np.cos(np.deg2rad(lat0))
    front = side * (sp * sin_lat + cp * cos_lat * cos_d) > 0
    x = cos_lat[front] * sin_d[front]
    y = cp * sin_lat[front] - sp * cos_lat[front] * cos_d[front]
    col = np.clip((size / 2 + radius * x).astype(np.int64), 0, size - 1)
    row = np.clip((size / 2 - radius * y).astype(np.int64), 0, size - 1)
    counts = np.bincount(
        (row * size + col) * NUM_CLASSES + cls[front], minlength=size * size * NUM_CLASSES
    ).reshape(size, size, NUM_CLASSES)
    img = counts.argmax(-1).astype(np.uint8) + 1
    img[counts.sum(-1) == 0] = 0
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/worldcover_train.parquet")
    p.add_argument("--out", default="outputs/globe/globe.gif")
    p.add_argument("--size", type=int, default=720, help="image width = height in pixels")
    p.add_argument("--frames", type=int, default=120, help="frames per full turn")
    p.add_argument("--ms", type=int, default=50, help="duration of one frame")
    p.add_argument("--tilt", type=float, default=20.0, help="latitude of the view centre")
    p.add_argument("--lon0", type=float, default=0.0, help="longitude of the view centre in frame 0")
    p.add_argument("--back", type=float, default=0.0, help="opacity of the far side (0 = hidden)")
    p.add_argument("--model", help="colour by this run's / ensemble's prediction instead of the label")
    args = p.parse_args()
    out = Path(args.out)
    gif = out.suffix.lower() == ".gif"

    coords, targets = load(args.data)
    lon, lat = np.deg2rad(coords.numpy().astype(np.float64)).T
    trig = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    if args.model:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        labels, targets = targets, predict(load_any(args.model, device), coords, device).cpu()
        print(f"{args.model}: agrees with the label on {(targets == labels).float().mean():.1%}", flush=True)
    cls = targets.numpy().astype(np.int64)

    rgb = np.array([[0, 0, 0]] + [[int(h[i : i + 2], 16) for i in (1, 3, 5)] for _, h in WORLDCOVER], np.uint8)
    palette = rgb.ravel().tolist() + [0, 0, 0] * (256 - len(rgb))  # index 0: transparent
    dither = np.tile(bayer(8), (args.size // 8 + 1,) * 2)[: args.size, : args.size]

    radius = args.size / 2 - 2
    frames = []
    for i in range(args.frames):
        lon0 = args.lon0 - 360 * i / args.frames  # Earth turns eastwards: surface moves left -> right
        img = render(*trig, cls, lon0, args.tilt, args.size, radius)
        alpha = (img > 0) * 255.0
        if args.back > 0:
            back = render(*trig, cls, lon0, args.tilt, args.size, radius, side=-1)
            show = (img == 0) & (back > 0) & (dither < args.back if gif else True)
            img = np.where(show, back, img)
            alpha = np.where(show, 255.0 * (1 if gif else args.back), alpha)
        if gif:
            im = Image.fromarray(img, mode="P")
            im.putpalette(palette)
            im.info["transparency"] = 0
        else:
            im = Image.fromarray(np.dstack((rgb[img], alpha.astype(np.uint8))), mode="RGBA")
        frames.append(im)

    out.parent.mkdir(parents=True, exist_ok=True)
    if gif:
        frames[0].save(
            out, save_all=True, append_images=frames[1:], duration=args.ms, loop=0,
            transparency=0, disposal=2, optimize=False,
        )
    else:  # .webp or .png (APNG), real alpha
        extra = {"lossless": True} if out.suffix.lower() == ".webp" else {"disposal": 1, "blend": 0}
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=args.ms, loop=0, **extra)
    frames[0].save(out.with_name(out.stem + "_still.png"))
    print(f"{len(coords):,} points, {args.frames} frames -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
