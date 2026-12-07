"""Evaluate trained SH-INR runs against simple baselines and draw a small figure.

Baselines (test accuracy): uniform random chance, chance with class frequencies,
majority class, 1-nearest neighbour on the sphere.

Usage:
    uv run python evaluate.py                       # all runs in outputs/*/summary.json
    uv run python evaluate.py --runs sh10_siren_h512x3 sh40_siren_h512x3

Writes outputs/eval/results.md, results.json and evaluation.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from train_sh import build_model, load  # noqa: E402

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


@torch.inference_mode()
def nearest_neighbour(train_x, train_y, test_x, device, chunk=16):
    """Class of the closest training point on the unit sphere."""

    def xyz(c):
        lon, lat = torch.deg2rad(c.double()).T
        v = torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), 1)
        return v.float().to(device)

    ref = xyz(train_x)
    idx = [((q[:, None] - ref) ** 2).sum(-1).argmin(1).cpu() for q in xyz(test_x).split(chunk)]
    return train_y[torch.cat(idx)]


@torch.inference_mode()
def predict(model, coords, device, chunk=2**16):
    return torch.cat([model(c.to(device)).argmax(1).cpu() for c in coords.split(chunk)])


def raster(coords, labels, res=0.25):
    """Labelled points -> lon/lat image (last point per cell wins), -1 = no data."""
    w, h = int(360 / res), int(180 / res)
    cols = ((coords[:, 0] + 180) / res).long().clamp(0, w - 1)
    rows = ((90 - coords[:, 1]) / res).long().clamp(0, h - 1)
    img = torch.full((h, w), -1)
    img[rows, cols] = labels
    return np.ma.masked_less(img.numpy(), 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", help="run names in outputs/ (default: all)")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--map-points", type=int, default=1_000_000, help="points drawn per map")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path("outputs/eval")
    out.mkdir(parents=True, exist_ok=True)
    train_x, train_y = load(args.data / "worldcover_train.parquet")
    test_x, test_y = load(args.data / "worldcover_test.parquet")

    # ---- baselines
    freq = torch.bincount(train_y, minlength=len(WORLDCOVER)).double() / len(train_y)
    majority = int(freq.argmax())
    print("1-NN ...", flush=True)
    nn_pred = nearest_neighbour(train_x, train_y, test_x, device)
    baselines = {
        "Random (uniform)": 1 / len(WORLDCOVER),
        "Random (class freq.)": float((freq**2).sum()),  # expected accuracy
        f"Majority ({WORLDCOVER[majority][0]})": float((test_y == majority).float().mean()),
        "1-nearest neighbour": float((nn_pred == test_y).float().mean()),
    }

    # ---- trained runs
    names = args.runs or sorted(
        d.name for d in Path("outputs").iterdir() if (d / "summary.json").exists() and (d / "model.pt").exists()
    )
    runs = []
    for name in names:
        s = json.loads((Path("outputs") / name / "summary.json").read_text())
        model = build_model(argparse.Namespace(**s)).to(device).eval()
        model.load_state_dict(torch.load(Path("outputs") / name / "model.pt", map_location=device))
        acc = float((predict(model, test_x, device) == test_y).float().mean())
        runs.append({**s, "name": name, "test_accuracy": acc, "model": model})
        print(f"{name}: test {acc:.4f}  train {s['train_accuracy']:.4f}", flush=True)
    runs.sort(key=lambda r: (r["degree"], r["name"]))

    # ---- table
    lines = [
        "| Method | Test accuracy | Train accuracy | Stored values P |",
        "|---|--:|--:|--:|",
    ]
    lines += [f"| {k} | {v:.4f} | | |" for k, v in baselines.items()]
    lines += [
        f"| {r['name']} | {r['test_accuracy']:.4f} | {r['train_accuracy']:.4f} | {r['stored_values_P']:,} |"
        for r in runs
    ]
    table = "\n".join(lines)
    print("\n" + table, flush=True)
    (out / "results.md").write_text(table + f"\n\nTest points: {len(test_y):,}\n")
    (out / "results.json").write_text(
        json.dumps(
            {
                "baselines": baselines,
                "runs": [{k: v for k, v in r.items() if k != "model"} for r in runs],
            },
            indent=2,
        )
    )

    # ---- figure: accuracy bars + ground truth / prediction maps
    g = torch.Generator().manual_seed(0)
    sel = torch.randperm(len(train_y), generator=g)[: args.map_points]
    map_x = train_x[sel]
    maps = [("Ground truth (WorldCover)", train_y[sel])]
    maps += [(f"{r['name']}  (L={r['degree']})", predict(r["model"], map_x, device)) for r in runs]

    ncols = 2
    nrows = 1 + (len(maps) + ncols - 1) // ncols
    fig = plt.figure(figsize=(13, 3.2 + 3.4 * (nrows - 1)), layout="constrained")
    gs = fig.add_gridspec(nrows, ncols, height_ratios=[1.0] + [1.15] * (nrows - 1))

    ax = fig.add_subplot(gs[0, :])
    labels = list(baselines) + [f"SH L={r['degree']} ({r['network']})" for r in runs]
    values = list(baselines.values()) + [r["test_accuracy"] for r in runs]
    colors = [BASELINE_COLOR] * len(baselines) + [MODEL_COLOR] * len(runs)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.6, color=colors, edgecolor="white", linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v + 0.008, yi, f"{v:.1%}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, labels, fontsize=9, color=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(f"Test accuracy ({len(test_y):,} held-out points)", loc="left", fontsize=11, color=INK)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c8c8c8")
    ax.tick_params(axis="both", colors=MUTED, length=0)
    ax.legend(
        handles=[Patch(color=BASELINE_COLOR, label="Baseline"), Patch(color=MODEL_COLOR, label="SH-INR")],
        loc="lower right",
        frameon=False,
        fontsize=9,
    )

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
