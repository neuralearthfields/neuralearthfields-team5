"""Compare trained runs with baselines on the val split, the holdout region and the test file.

Baselines: uniform random, random by class frequency, majority class and k-nearest
neighbours (k = 1, 5, 15; references = the training split) on the sphere.
Run scores are read from each run's summary.json (computed at the end of training).
Splits use the default --val-frac / --holdout / --split-seed of train.py unless given.

Usage:
    uv run python evaluate.py                        # all runs in outputs/*/summary.json
    uv run python evaluate.py --runs 'sh39_*' --out outputs/eval_resiren_depth

Runs that differ only in --seed are also summarised as mean ± std.
Writes <out>/results.md, results.json and evaluation.png (default out: outputs/eval).
"""

import argparse
import fnmatch
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from nef.config import make_parser, resolve  # noqa: E402
from nef.data import NUM_CLASSES, load, region_box, split  # noqa: E402
from nef.model import load_model, predict  # noqa: E402

WORLDCOVER = [
    ("Tree cover", "#006400"),
    ("Shrubland", "#ffbb22"),
    ("Grassland", "#ffff4c"),
    ("Cropland", "#f096ff"),
    ("Built-up", "#fa0000"),
    ("Bare / sparse", "#b4b4b4"),
    ("Snow / ice", "#f0f0f0"),
    ("Water", "#0064c8"),
    ("Herbaceous wetland", "#0096a0"),
    ("Mangroves", "#00cf75"),
    ("Moss / lichen", "#fae6a0"),
]
MODEL_COLOR, BASELINE_COLOR, INK, MUTED = "#2a6fdb", "#a3a3a3", "#1f1f1f", "#6b6b6b"
SPLITS = ("val", "holdout", "test")
KS = (1, 5, 15)


def unit(coords):
    lon, lat = torch.deg2rad(coords.double()).T
    return torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), 1)


@torch.inference_mode()
def knn(ref_x, ref_y, query_x, device, chunk=256):
    """{k: predictions}: majority vote of the k nearest references, ties to the nearer.

    float64 dot products resolve distances down to ~10 cm on the unit sphere.
    """
    ref, ref_y = unit(ref_x).to(device), ref_y.to(device)
    rank_bonus = 1e-3 * torch.linspace(1, 0, max(KS), device=device, dtype=torch.float64)
    preds = {k: [] for k in KS}
    for q in unit(query_x).split(chunk):
        labels = ref_y[(q.to(device) @ ref.T).topk(max(KS), dim=1).indices]  # nearest first
        for k in KS:
            votes = F.one_hot(labels[:, :k], NUM_CLASSES).double() * (1 + rank_bonus[:k, None])
            preds[k].append(votes.sum(1).argmax(1).cpu())
    return {k: torch.cat(v) for k, v in preds.items()}


def raster(coords, labels, res=0.25):
    """Labelled points -> lon/lat image (last point per cell wins), -1 = no data."""
    w, h = int(360 / res), int(180 / res)
    cols = ((coords[:, 0] + 180) / res).long().clamp(0, w - 1)
    rows = ((90 - coords[:, 1]) / res).long().clamp(0, h - 1)
    img = torch.full((h, w), -1)
    img[rows, cols] = labels
    return np.ma.masked_less(img.numpy(), 0)


def fmt(v, std=None):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f"{v:.4f}" if std is None else f"{v:.4f} ± {std:.4f}"


def seed_summary(runs):
    """Mean ± std over runs whose configs differ only in --seed."""
    keys = set(vars(make_parser().parse_args([]))) - {"seed", "name", "data", "eval_every"}
    groups = {}
    for r in runs:
        cfg = resolve({k: v for k, v in r.items() if k in keys or k == "network"})
        groups.setdefault(json.dumps({k: cfg[k] for k in sorted(keys)}, default=str), []).append(r)
    lines = [
        "| Config (first run) | Seeds | Val | Holdout | Test | E (all points) | P |",
        "|---|--:|--:|--:|--:|--:|--:|",
    ]
    for group in groups.values():
        cells = []
        for s in SPLITS:
            v = [r.get(f"{s}_accuracy") for r in group]
            cells.append("–" if None in v else fmt(np.mean(v), np.std(v)))
        e = np.array([r["train_errors_E"] for r in group], dtype=float)
        lines.append(
            f"| {group[0]['name']} | {len(group)} | {' | '.join(cells)} "
            f"| {e.mean():,.0f} ± {e.std():,.0f} | {group[0]['stored_values_P']:,} |"
        )
    return "\n".join(lines)


def main():
    defaults = make_parser().parse_args([])
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=["*"], help="run names or glob patterns in outputs/")
    p.add_argument("--out", type=Path, default=Path("outputs/eval"))
    p.add_argument("--data", type=Path, default=defaults.data)
    p.add_argument("--val-frac", type=float, default=defaults.val_frac)
    p.add_argument("--holdout", default=defaults.holdout)
    p.add_argument("--split-seed", type=int, default=defaults.split_seed)
    p.add_argument("--knn-points", type=int, default=50_000, help="query subsample per split for k-NN")
    p.add_argument("--map-points", type=int, default=1_000_000, help="points drawn per map")
    p.add_argument("--include-other-splits", action="store_true",
                   help="also list runs trained on another split (val/holdout shown as –)")  # fmt: skip
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    all_x, all_y = load(args.data / "worldcover_train.parquet")
    parts = split(all_x, args.val_frac, args.holdout, args.split_seed)
    data = {s: (all_x[parts[s]], all_y[parts[s]]) for s in ("val", "holdout")}
    data["test"] = load(args.data / "worldcover_test.parquet")
    train_x, train_y = all_x[parts["train"]], all_y[parts["train"]]
    sizes = {s: len(y) for s, (_, y) in data.items()}
    print(f"{len(train_y):,} train, " + ", ".join(f"{n:,} {s}" for s, n in sizes.items()), flush=True)

    # ---- baselines per split
    freq = torch.bincount(train_y, minlength=NUM_CLASSES).double() / len(train_y)
    majority = int(freq.argmax())
    names = ["Random (uniform)", "Random (class freq.)", f"Majority ({WORLDCOVER[majority][0]})"]
    names += [f"{k}-nearest neighbour" for k in KS]
    baselines = {n: {} for n in names}
    g = torch.Generator().manual_seed(0)
    for s, (x, y) in data.items():
        if not len(y):
            continue
        sub = torch.randperm(len(y), generator=g)[: args.knn_points]
        print(f"k-NN on {len(sub):,} {s} points ...", flush=True)
        preds = knn(train_x, train_y, x[sub], device, chunk=256 if device.type == "cuda" else 16)
        baselines[names[0]][s] = 1 / NUM_CLASSES
        baselines[names[1]][s] = float((freq**2).sum())  # expected accuracy
        baselines[names[2]][s] = float((y == majority).float().mean())
        for k in KS:
            baselines[f"{k}-nearest neighbour"][s] = float((preds[k] == y[sub]).float().mean())

    # ---- trained runs (scores from summary.json)
    run_names = sorted(
        d.name
        for d in Path("outputs").iterdir()
        if (d / "summary.json").exists()
        and (d / "model.pt").exists()
        and any(fnmatch.fnmatch(d.name, pat) for pat in args.runs)
    )
    runs = []
    for name in run_names:
        model, s = load_model(Path("outputs") / name, device)
        r = {**s, "name": name, "model": model}
        split_cfg = {k: resolve(s)[k] for k in ("val_frac", "holdout", "split_seed")}
        if split_cfg != {"val_frac": args.val_frac, "holdout": args.holdout, "split_seed": args.split_seed}:
            if not args.include_other_splits:
                print(f"{name}: skipped, trained on another split {split_cfg}", flush=True)
                continue
            r["val_accuracy"] = r["holdout_accuracy"] = None  # other split: not comparable
        runs.append(r)
        print(f"{name}: " + "  ".join(f"{sp} {fmt(r.get(f'{sp}_accuracy'))}" for sp in SPLITS), flush=True)
    runs.sort(key=lambda r: (r["degree"], r["name"]))

    # ---- tables
    lines = [
        f"Splits: val = {args.val_frac:.0%} random ({sizes['val']:,} pts), "
        f"holdout = {args.holdout} ({sizes['holdout']:,} pts), test = file ({sizes['test']:,} pts); "
        f"k-NN on ≤ {args.knn_points:,} points per split. '–' = not comparable (other split).",
        "",
        "| Method | Val | Holdout | Test | E (all points) | P |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    lines += [f"| {n} | {' | '.join(fmt(b.get(s)) for s in SPLITS)} | | |" for n, b in baselines.items()]
    lines += [
        f"| {r['name']} | {' | '.join(fmt(r.get(f'{s}_accuracy')) for s in SPLITS)} "
        f"| {r['train_errors_E']:,} | {r['stored_values_P']:,} |"
        for r in runs
    ]
    lines += ["", seed_summary(runs)]
    table = "\n".join(lines)
    print("\n" + table, flush=True)
    (out / "results.md").write_text(table + "\n")
    (out / "results.json").write_text(
        json.dumps(
            {"splits": sizes, "baselines": baselines, "runs": [{k: v for k, v in r.items() if k != "model"} for r in runs]},
            indent=2,
        )
    )

    # ---- figure: val accuracy bars + ground truth / prediction maps
    sel = torch.randperm(len(all_y), generator=torch.Generator().manual_seed(0))[: args.map_points]
    map_x = all_x[sel]
    maps = [("Ground truth (WorldCover)", all_y[sel])]
    maps += [(r["name"], predict(r["model"], map_x, device)) for r in runs]

    ncols = 2
    nrows = 1 + (len(maps) + ncols - 1) // ncols
    fig = plt.figure(figsize=(13, 3.2 + 3.4 * (nrows - 1)), layout="constrained")
    gs = fig.add_gridspec(nrows, ncols, height_ratios=[1.0] + [1.15] * (nrows - 1))

    ax = fig.add_subplot(gs[0, :])
    bars = [(n, b.get("val"), BASELINE_COLOR) for n, b in baselines.items()]
    bars += [(r["name"], r.get("val_accuracy"), MODEL_COLOR) for r in runs]
    bars = [b for b in bars if b[1] is not None]
    y = np.arange(len(bars))[::-1]
    ax.barh(y, [b[1] for b in bars], height=0.6, color=[b[2] for b in bars], edgecolor="white", linewidth=2)
    for yi, (_, v, _) in zip(y, bars, strict=True):
        ax.text(v + 0.008, yi, f"{v:.1%}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [b[0] for b in bars], fontsize=9, color=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(
        f"Val accuracy ({args.val_frac:.0%} random split, {sizes['val']:,} points)",
        loc="left", fontsize=11, color=INK,
    )  # fmt: skip
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c8c8c8")
    ax.tick_params(axis="both", colors=MUTED, length=0)
    ax.legend(
        handles=[Patch(color=BASELINE_COLOR, label="Baseline"), Patch(color=MODEL_COLOR, label="Model")],
        loc="lower right",
        frameon=False,
        fontsize=9,
    )

    box = region_box(args.holdout)
    cmap = ListedColormap([c for _, c in WORLDCOVER])
    cmap.set_bad("#dbe7f3")
    for i, (title, lab) in enumerate(maps):
        mx = fig.add_subplot(gs[1 + i // ncols, i % ncols])
        mx.imshow(
            raster(map_x, lab),
            cmap=cmap,
            vmin=-0.5,
            vmax=len(WORLDCOVER) - 0.5,
            extent=(-180, 180, -90, 90),
            interpolation="nearest",
        )
        if box:  # holdout region outline
            lon0, lon1, lat0, lat1 = box
            mx.add_patch(Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0, fill=False, ec=INK, lw=0.8, ls="--"))
        mx.set_title(title, loc="left", fontsize=10, color=INK)
        mx.set_xticks([])
        mx.set_yticks([])
        for spine in mx.spines.values():
            spine.set_visible(False)
    fig.legend(
        handles=[Patch(color=c, label=n) for n, c in WORLDCOVER],
        loc="outside lower center",
        ncol=6,
        frameon=False,
        fontsize=8,
    )
    fig.savefig(out / "evaluation.png", dpi=130, facecolor="white")
    print(f"\nwrote {out}/results.md, results.json, evaluation.png", flush=True)


if __name__ == "__main__":
    main()
