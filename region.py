"""Regional test bed: compare methods on one box with dense image embeddings.

All WorldCover labels inside --region are split into --folds random folds; every method
is trained on the other folds and scored on the held-out one, so the pooled accuracy
covers every label in the box. Always reported:
  - majority class and k-NN on the labels;
  - linear probes (logistic regression) on (a) the image embedding of the fragment nearest
    to each label, (b) the label histogram of its 15 nearest training labels (leave-one-out
    for training points), (c) both: does the image add information on top of the labels?
    (b) vs (c) is also split by neighbourhood purity (share of the majority class among
    the 15 neighbours): homogeneous areas vs. mosaics.
Then, unless --steps 0, the INR logits = head(NN(PE(x))) with --method and --pe local.

Dense embeddings: Major TOM Core-S2L1C-SSL4EO (SSL4EO ResNet50-DINO, 224 px = 2.24 km
fragments, ~2 km apart). --prepare finds the parquet files that overlap the box (from the
remote footers), downloads them to --majortom-dir and writes, next to them,
majortom_ssl4eo_<region>.pt (raw) and mt_<region>_ssl4eo.pt (PCA-whitened targets for
--method multitask).

Usage:
    uv run python region.py --region europe_wc --prepare                # once per region
    uv run python region.py --region europe_wc --steps 0                # baselines + probes only
    uv run python region.py --region europe_wc --method multitask \\
        --mt-targets /lustre/mlnvme/data/jhecht_hpc-nef/majortom/mt_europe_wc_ssl4eo.pt
"""

import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from nef.config import parse_args, run_name
from nef.data import NUM_CLASSES, load, region_box, region_mask
from nef.methods import METHODS, fit_whitening
from nef.model import build_model

MAJORTOM_DIR = Path("/lustre/mlnvme/data/jhecht_hpc-nef/majortom")
REPO = "Major-TOM/Core-S2L1C-SSL4EO"
FRAGMENT_KM = 2.24  # 224 px at 10 m
PROBE_DIM = 32  # whitened PCA components of the image embedding used by the probes
PURITY_BINS = (0.0, 0.5, 0.8, 1.01)


def add_args(p):
    g = p.add_argument_group("regional test")
    g.add_argument("--folds", type=int, default=5)
    g.add_argument("--prepare", action="store_true", help="only download/build the embedding files for --region")
    g.add_argument("--majortom-dir", type=Path, default=MAJORTOM_DIR)
    g.add_argument("--whiten-dim", type=int, default=256, help="PCA components kept as multitask targets")
    p.set_defaults(pe="local", hidden=256, layers=3, w0_initial=30.0, steps=2000, eval_every=250)


def emb_path(args):
    return args.majortom_dir / f"majortom_ssl4eo_{args.region}.pt"


def remote_files(box):
    """Parquet files of REPO whose centre lat/lon range overlaps the box (footer statistics only)."""
    from huggingface_hub import HfFileSystem

    lon0, lon1, lat0, lat1 = box
    fs = HfFileSystem()
    hits = []
    for f in sorted(fs.ls(f"datasets/{REPO}/embeddings", detail=False)):
        md = pq.ParquetFile(fs.open(f)).metadata
        names = [md.schema.column(j).name for j in range(md.num_columns)]
        for rg in range(md.num_row_groups):
            lat, lon = (md.row_group(rg).column(names.index(c)).statistics for c in ("centre_lat", "centre_lon"))
            if lat.max >= lat0 and lat.min <= lat1 and lon.max >= lon0 and lon.min <= lon1:
                hits.append(f.split("/", 3)[-1])  # embeddings/part_....parquet
                break
    return hits


def prepare(args):
    from huggingface_hub import hf_hub_download

    box = lon0, lon1, lat0, lat1 = region_box(args.region)
    files = remote_files(box)
    print(f"{len(files)} files overlap {box}", flush=True)
    coords, emb, stamps = [], [], []
    for name in files:
        f = Path(hf_hub_download(REPO, name, repo_type="dataset", local_dir=args.majortom_dir))
        ll = pq.read_table(f, columns=["centre_lon", "centre_lat"])
        lon, lat = (torch.from_numpy(ll[c].to_numpy()) for c in ("centre_lon", "centre_lat"))
        rows = ((lon >= lon0) & (lon <= lon1) & (lat >= lat0) & (lat <= lat1)).nonzero().squeeze(1)
        if len(rows):  # one row group per file and no page index: read the column whole, then take
            t = pq.read_table(f, columns=["embedding", "timestamp"]).take(rows.numpy())
            values = t["embedding"].combine_chunks().flatten().to_numpy()
            emb.append(torch.from_numpy(values).view(len(rows), -1).clone())
            coords.append(torch.stack((lon[rows], lat[rows]), 1))
            stamps += t["timestamp"].to_pylist()
        print(f"{f.name}: {len(rows):,} fragments in the box", flush=True)
    coords, emb = torch.cat(coords).float(), torch.cat(emb).float()
    torch.save({"coords": coords, "emb": emb, "timestamp": stamps}, emb_path(args))
    mu, W = fit_whitening(emb, args.whiten_dim)  # unlabelled image data only
    out = args.majortom_dir / f"mt_{args.region}_ssl4eo.pt"
    torch.save({"coords": coords, "target": (emb - mu) @ W, "fragment_km": FRAGMENT_KM}, out)
    years = sorted({s[:4] for s in stamps})
    print(f"{len(coords):,} fragments, embedding dim {emb.shape[1]}, years {years} -> {emb_path(args)}, {out}")


def unit(c):
    """Unit vectors in float64: in float32, cos of distances below ~1.5 km all round to 1."""
    lon, lat = torch.deg2rad(c[:, 0].double()), torch.deg2rad(c[:, 1].double())
    return torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), 1)


def nearest(q, ref, k, device, skip_self=False):
    """Indices [len(q), k] of the k nearest ref points on the sphere, in GPU-sized chunks."""
    ref_u = unit(ref).to(device)
    chunk = max(1, int(2e8 // len(ref)))
    out = []
    for c in q.split(chunk):
        idx = (unit(c).to(device) @ ref_u.T).topk(k + skip_self, dim=1).indices
        out.append(idx[:, int(skip_self) :].cpu())
    return torch.cat(out)


def logistic_probe(f_tr, y_tr, f_va, device, l2=1e-2):
    """Multinomial logistic regression on standardised features (L-BFGS); predicted classes."""
    mu, sd = f_tr.mean(0), f_tr.std(0).clamp_min(1e-6)
    f_tr, f_va, y_tr = ((f_tr - mu) / sd).to(device), ((f_va - mu) / sd).to(device), y_tr.to(device)
    W = torch.zeros(f_tr.shape[1], NUM_CLASSES, device=device, requires_grad=True)
    b = torch.zeros(NUM_CLASSES, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(f_tr @ W + b, y_tr) + l2 * W.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (f_va @ W + b).argmax(1).cpu()


def train_fold(args, x_tr, y_tr, x_va, y_va, device):
    model = build_model(args).to(device)
    method = METHODS[args.method](model, vars(args)).to(device)
    opt = torch.optim.AdamW([*model.parameters(), *method.parameters()], lr=args.lr, weight_decay=args.weight_decay)
    x_tr, y_tr, x_va, y_va = (t.to(device) for t in (x_tr, y_tr, x_va, y_va))

    def accuracy(x, y):
        return torch.cat([model(c).argmax(1) for c in x.split(65536)]).eq(y).float().mean().item()

    curve = []
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(y_tr), (min(args.batch_size, len(y_tr)),), device=device)
        loss, _ = method.loss(model, model.pe(x_tr[idx]), y_tr[idx], step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                curve.append((step, accuracy(x_tr, y_tr), accuracy(x_va, y_va)))
            model.train()
    with torch.no_grad():
        return torch.cat([model.eval()(c).argmax(1) for c in x_va.split(65536)]).cpu(), curve


def main():
    args = parse_args(extend=add_args)
    if args.prepare:
        return prepare(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    name = args.name or (run_name(args) if args.steps else "baselines")
    out = Path("outputs/region") / f"{args.region}_{name}"
    out.mkdir(parents=True, exist_ok=True)

    all_x, all_y = load(args.data / "worldcover_train.parquet")
    keep = region_mask(all_x, args.region)
    x, y = all_x[keep], all_y[keep]
    folds = torch.randperm(len(y), generator=torch.Generator().manual_seed(args.split_seed)).chunk(args.folds)
    print(f"{args.region}: {len(y):,} labels, {args.folds} folds; {vars(args)}", flush=True)

    d = torch.load(emb_path(args))
    frag = nearest(x, d["coords"], 1, device).squeeze(1)
    km = torch.rad2deg(torch.arccos((unit(x) * unit(d["coords"][frag])).sum(1).clamp(-1, 1))) * 111.32
    mu, W = fit_whitening(d["emb"], PROBE_DIM)
    img = (d["emb"][frag] - mu) @ W
    del d
    print(f"{len(frag):,} labels -> nearest fragment centre: median {km.median():.2f} km, max {km.max():.2f} km", flush=True)

    keys = ["majority", "1-NN", "5-NN", "15-NN", "probe: image", "probe: labels (15-NN hist)", "probe: labels + image"]
    keys += ["INR"] if args.steps else []
    preds = {k: torch.empty_like(y) for k in keys}
    purity = torch.empty(len(y))
    curves, t0 = [], time.time()
    for i, va in enumerate(folds):
        tr = torch.cat([f for j, f in enumerate(folds) if j != i])
        preds["majority"][va] = torch.bincount(y[tr]).argmax()
        nb_va = y[tr][nearest(x[va], x[tr], 15, device)]  # [va, 15] neighbour labels
        for k in (1, 5, 15):
            preds[f"{k}-NN"][va] = F.one_hot(nb_va[:, :k], NUM_CLASSES).sum(1).argmax(1)
        h_va = F.one_hot(nb_va, NUM_CLASSES).float().mean(1)
        h_tr = F.one_hot(y[tr][nearest(x[tr], x[tr], 15, device, skip_self=True)], NUM_CLASSES).float().mean(1)
        purity[va] = h_va.max(1).values
        preds["probe: image"][va] = logistic_probe(img[tr], y[tr], img[va], device)
        preds["probe: labels (15-NN hist)"][va] = logistic_probe(h_tr, y[tr], h_va, device)
        both_tr, both_va = torch.cat((h_tr, img[tr]), 1), torch.cat((h_va, img[va]), 1)
        preds["probe: labels + image"][va] = logistic_probe(both_tr, y[tr], both_va, device)
        msg = f"fold {i + 1}/{args.folds}: baselines done"
        if args.steps:
            preds["INR"][va], curve = train_fold(args, x[tr], y[tr], x[va], y[va], device)
            curves.append(curve)
            msg += f", INR val {(preds['INR'][va] == y[va]).float().mean():.4f} (train {curve[-1][1]:.4f})"
        print(f"{msg}  {time.time() - t0:.0f}s", flush=True)

    acc = {k: (p == y).float().mean().item() for k, p in preds.items()}
    per_fold = {k: [(p[va] == y[va]).float().mean().item() for va in folds] for k, p in preds.items()}
    by_purity = {}
    for a, b in zip(PURITY_BINS, PURITY_BINS[1:]):
        m = (purity >= a) & (purity < b)
        by_purity[f"{a:.1f}-{min(b, 1):.1f}"] = {"n": int(m.sum()), **{k: (p[m] == y[m]).float().mean().item() for k, p in preds.items()}}
    mean_curve = []
    if curves:
        mean_curve = [(s, sum(c[j][1] for c in curves) / len(curves), sum(c[j][2] for c in curves) / len(curves))
                      for j, (s, _, _) in enumerate(curves[0])]  # fmt: skip
    summary = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "name": name,
               "n_labels": len(y), "accuracy": acc, "per_fold": per_fold, "by_purity": by_purity,
               "curve_step_train_val": mean_curve, "fragment_km_median": km.median().item()}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{args.region}, {len(y):,} labels, {args.folds}-fold CV" + (f", INR = {name}" if args.steps else ""))
    print(f"{'method':<30}{'acc':>8}{'fold std':>10}" + "".join(f"{'pur ' + k:>14}" for k in by_purity))
    for k, a in acc.items():
        cols = "".join(f"{100 * v[k]:14.2f}" for v in by_purity.values())
        print(f"{k:<30}{100 * a:8.2f}{100 * torch.tensor(per_fold[k]).std():10.2f}{cols}")
    print(f"{'(n per purity bin)':<48}" + "".join(f"{v['n']:14,}" for v in by_purity.values()))
    if mean_curve:
        print("INR mean curve (step: train / val):", "  ".join(f"{s}: {100 * t:.1f}/{100 * v:.1f}" for s, t, v in mean_curve))


if __name__ == "__main__":
    main()
