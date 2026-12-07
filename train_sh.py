"""Spherical-harmonics INR (SatCLIP-style location encoder) for WorldCover.

(lon, lat) -> real spherical harmonics up to degree L -> SIREN/MLP -> 11 logits.

Usage:
    uv run python train_sh.py --degree 20
    uv run python train_sh.py --degree 40 --network mlp --steps 30000
    uv run python train_sh.py --preset satclip --legendre-polys 40          # as in SatCLIP
    uv run python train_sh.py --preset satclip --legendre-polys 40 --dropout 0

Presets (PRESETS below) only change defaults; any flag given explicitly wins.
Outputs land in outputs/<name>/: model.onnx, submission.zip, metrics.csv, summary.json.
"""

import argparse
import copy
import hashlib
import itertools
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import onnx
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import nn

CLASS_CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype="uint8")
NUM_CLASSES = len(CLASS_CODES)

PRESETS = {
    # SatCLIP location encoder (github.com/microsoft/satclip, location_encoder.py):
    # its SH convention, SirenNet(w0=1, w0_initial=30, dropout=True -> p=0.5) with a
    # SIREN-initialised linear last layer, capacity 256, 2 hidden layers.
    "satclip": dict(
        sh="satclip", network="siren", hidden=256, layers=2,
        w0=1.0, w0_initial=30.0, siren_head=True, dropout=0.5,
    ),
}  # fmt: skip


# --------------------------------------------------------------------------- data
def load(path):
    table = pq.read_table(path, columns=["worldcover", "geometry"])
    lon = pc.struct_field(table["geometry"], "x").to_numpy()
    lat = pc.struct_field(table["geometry"], "y").to_numpy()
    coords = torch.from_numpy(np.column_stack((lon, lat)).astype("float32"))
    targets = torch.from_numpy(np.searchsorted(CLASS_CODES, table["worldcover"].to_numpy()))
    return coords, targets


# ----------------------------------------------------------------- SH encoding
class SphericalHarmonics(nn.Module):
    """Real spherical harmonics Y_l^m for l = 0..L, giving (L+1)^2 features.

    Uses the fully normalised associated-Legendre recurrence, vectorised over m,
    so it is numerically stable in float32 up to high degrees and exports to ONNX
    with only elementwise ops (L+1 loop iterations, unrolled at export time).

    satclip=False: features have mean square 1 over the sphere; order is all cos
        terms (m >= 0) by l, then all sin terms (m >= 1) by l.
    satclip=True: identical to SatCLIP's closed-form SH (theta = lat + 90°,
        phi = lon + 180°, Condon-Shortley phase, orthonormal 1/sqrt(4 pi) scaling,
        order m = -l..l per l). Same function space; only signs, scale and order differ.
    """

    def __init__(self, degree, satclip=False):
        super().__init__()
        L = degree
        self.degree = L
        self.satclip = satclip
        m = torch.arange(L + 1, dtype=torch.float64)
        # P̄_m^m = c_m sin(theta)^m with c_m = prod_{k=1..m} sqrt((2k+1)/(2k)), c_0 = 1
        c = torch.ones(L + 1, dtype=torch.float64)
        for k in range(1, L + 1):
            c[k] = c[k - 1] * math.sqrt((2 * k + 1) / (2 * k))
        # Recurrence P̄_l^m = a (x P̄_{l-1}^m - b P̄_{l-2}^m), only for m < l.
        a = torch.zeros(L + 1, L + 1, dtype=torch.float64)
        b = torch.zeros(L + 1, L + 1, dtype=torch.float64)
        for l in range(1, L + 1):
            for mm in range(l):
                a[l, mm] = math.sqrt((4 * l * l - 1) / (l * l - mm * mm))
                b[l, mm] = math.sqrt(max(0.0, ((l - 1) ** 2 - mm * mm) / (4 * (l - 1) ** 2 - 1)))
        scale = torch.full((L + 1,), math.sqrt(2.0), dtype=torch.float64)
        scale[0] = 1.0  # m = 0 has no sqrt(2)
        # Features are picked from [cos grid | sin grid], entry (l, m) at l*(L+1)+m.
        cos = lambda l, mm: l * (L + 1) + mm
        sin = lambda l, mm: (L + 1) ** 2 + l * (L + 1) + mm
        if satclip:
            scale *= (-1.0) ** m / math.sqrt(4 * math.pi)
            idx = [
                f(l, mm)
                for l in range(L + 1)
                for f, mm in [(sin, k) for k in range(l, 0, -1)] + [(cos, k) for k in range(l + 1)]
            ]
        else:
            idx = [cos(l, mm) for l in range(L + 1) for mm in range(l + 1)]
            idx += [sin(l, mm) for l in range(L + 1) for mm in range(1, l + 1)]
        self.register_buffer("m", m.float(), persistent=False)
        self.register_buffer("c", c.float(), persistent=False)
        self.register_buffer("a", a.float(), persistent=False)
        self.register_buffer("ab", (a * b).float(), persistent=False)
        self.register_buffer("scale", scale.float(), persistent=False)
        self.register_buffer("idx", torch.tensor(idx), persistent=False)

    @property
    def out_dim(self):
        return (self.degree + 1) ** 2

    def forward(self, coords):
        rad = coords * (torch.pi / 180)
        lon, lat = rad[:, 0:1], rad[:, 1:2]
        x = lat.sin()  # cos(colatitude)
        s = lat.cos().clamp_min(0)  # sin(colatitude) >= 0
        if self.satclip:  # cos(lat + 90°) = -sin(lat); phi = lon + 180°
            x, lon = -x, lon + torch.pi
        pmm = self.c * s.pow(self.m)  # [B, L+1], P̄_m^m
        onehot = torch.eye(self.degree + 1, device=coords.device, dtype=coords.dtype)
        prev2 = torch.zeros_like(pmm)
        prev1 = torch.zeros_like(pmm)
        rows = []
        for l in range(self.degree + 1):
            cur = self.a[l] * x * prev1 - self.ab[l] * prev2 + onehot[l] * pmm
            rows.append(cur)
            prev2, prev1 = prev1, cur
        p = torch.stack(rows, 1) * self.scale  # [B, L+1 (l), L+1 (m)]
        mlon = lon * self.m  # [B, L+1]
        cos_part = (p * mlon.cos().unsqueeze(1)).flatten(1)
        sin_part = (p * mlon.sin().unsqueeze(1)).flatten(1)
        return torch.cat((cos_part, sin_part), 1).index_select(1, self.idx)


# ---------------------------------------------------------------------- networks
class Sine(nn.Module):
    def __init__(self, w0):
        super().__init__()
        self.w0 = w0

    def forward(self, x):
        return torch.sin(self.w0 * x)


def siren_layer(dim_in, dim_out, w0, first):
    layer = nn.Linear(dim_in, dim_out)
    bound = 1 / dim_in if first else math.sqrt(6 / dim_in) / w0
    nn.init.uniform_(layer.weight, -bound, bound)
    nn.init.uniform_(layer.bias, -bound, bound)
    return layer


def build_model(cfg):
    """cfg: argparse namespace or summary.json dict; options added later get defaults."""
    defaults = vars(make_parser().parse_args([]))
    cfg = {**defaults, **(vars(cfg) if isinstance(cfg, argparse.Namespace) else cfg)}
    enc = SphericalHarmonics(cfg["degree"], satclip=cfg["sh"] == "satclip")
    dims = [enc.out_dim] + [cfg["hidden"]] * cfg["layers"]
    w0, w0_first = cfg["w0"], cfg["w0_initial"] or cfg["w0"]
    layers = [enc]
    for i, (d_in, d_out) in enumerate(itertools.pairwise(dims)):
        if cfg["network"] == "siren":
            w = w0_first if i == 0 else w0
            layers += [siren_layer(d_in, d_out, w, first=i == 0), Sine(w)]
        else:
            layers += [nn.Linear(d_in, d_out), nn.ReLU()]
        if cfg["dropout"]:
            layers.append(nn.Dropout(cfg["dropout"]))
    if cfg["siren_head"]:
        layers.append(siren_layer(dims[-1], NUM_CLASSES, w0, first=False))
    else:
        layers.append(nn.Linear(dims[-1], NUM_CLASSES))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------- training
@torch.inference_mode()
def predict(model, coords, chunk=2**16):
    return torch.cat([model(c).argmax(1) for c in coords.split(chunk)])


def stored_values(path):
    graph = onnx.load(path, load_external_data=False).graph
    tensors = list(graph.initializer) + [
        a.t for n in graph.node for a in n.attribute if a.type == onnx.AttributeProto.TENSOR
    ]
    return sum(math.prod(t.dims) for t in tensors)


def export(model, out):
    program = torch.onnx.export(
        copy.deepcopy(model).cpu().eval(),
        (torch.zeros(2, 2),),
        input_names=["coords"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
        dynamo=True,
    )
    program.save(out / "model.onnx")
    onnx.checker.check_model(out / "model.onnx")
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_STORED) as archive:
        archive.write(out / "model.onnx", arcname="model.onnx")


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS), help="sets defaults; explicit flags win")
    # encoder
    p.add_argument("--degree", type=int, default=20, help="max SH degree L ((L+1)^2 features)")
    p.add_argument("--legendre-polys", type=int, help="SatCLIP naming: N polys = --degree N-1")
    p.add_argument("--sh", choices=["ours", "satclip"], default="ours", help="SH convention")
    # network
    p.add_argument("--network", choices=["siren", "mlp"], default="siren")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--layers", type=int, default=3, help="number of hidden layers")
    p.add_argument("--w0", type=float, default=1.0, help="SIREN frequency")
    p.add_argument("--w0-initial", type=float, help="SIREN frequency of the first layer (default w0)")
    p.add_argument("--siren-head", action=argparse.BooleanOptionalAction, default=False,
                   help="SIREN init for the output layer (as SatCLIP)")  # fmt: skip
    p.add_argument("--dropout", type=float, default=0.0, help="after each hidden layer")
    # training
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--name", default=None, help="run name (default: settings + config hash)")
    return p


def parse_args():
    p = make_parser()
    preset = p.parse_known_args()[0].preset
    if preset:
        p.set_defaults(**PRESETS[preset])
    args = p.parse_args()
    if args.legendre_polys is not None:
        args.degree = args.legendre_polys - 1
    del args.legendre_polys  # --degree is the single source of truth
    return args


def run_name(args):
    """Readable prefix + hash of every setting, so variants never overwrite each other."""
    cfg = {k: v for k, v in vars(args).items() if k not in ("name", "data", "eval_every")}
    digest = hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:6]
    return f"{args.preset or 'sh'}{args.degree}_{args.network}_h{args.hidden}x{args.layers}_{digest}"


def main():
    args = parse_args()
    name = args.name or run_name(args)
    out = Path("outputs") / name
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"run {name} on {device}: {vars(args)}", flush=True)

    train_x, train_y = (t.to(device) for t in load(args.data / "worldcover_train.parquet"))
    test_x, test_y = (t.to(device) for t in load(args.data / "worldcover_test.parquet"))
    print(f"{len(train_y):,} train / {len(test_y):,} test points", flush=True)

    model = build_model(args).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SH features: {model[0].out_dim}, parameters: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = min(500, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup
        if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    log = open(out / "metrics.csv", "w")
    log.write("step,train_loss,train_acc_batch,test_acc,lr,elapsed_s\n")
    n = len(train_y)
    perm, pos = torch.randperm(n, device=device), 0
    t0 = time.time()
    for step in range(1, args.steps + 1):
        if pos + args.batch_size > n:
            perm, pos = torch.randperm(n, device=device), 0
        idx = perm[pos : pos + args.batch_size]
        pos += args.batch_size
        x, y = train_x[idx], train_y[idx]
        with torch.no_grad():
            feats = model[0](x)  # encoder has no parameters
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model[1:](feats)
        loss = F.cross_entropy(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            test_acc = (predict(model, test_x) == test_y).float().mean().item()
            batch_acc = (logits.argmax(1) == y).float().mean().item()
            model.train()
            lr = sched.get_last_lr()[0]
            el = time.time() - t0
            print(
                f"step {step:6d}  loss {loss.item():.4f}  batch_acc {batch_acc:.4f}  "
                f"test_acc {test_acc:.4f}  lr {lr:.2e}  {el:.0f}s",
                flush=True,
            )
            log.write(f"{step},{loss.item():.5f},{batch_acc:.5f},{test_acc:.5f},{lr:.3e},{el:.1f}\n")
            log.flush()
    log.close()

    model.eval()
    torch.save(model.state_dict(), out / "model.pt")
    train_pred = predict(model, train_x)
    errors = int((train_pred != train_y).sum())
    test_acc = (predict(model, test_x) == test_y).float().mean().item()
    export(model, out)
    P = stored_values(out / "model.onnx")
    summary = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "name": name,
        "parameters": n_params,
        "stored_values_P": P,
        "train_errors_E": errors,
        "train_accuracy": 1 - errors / n,
        "efficiency_score": P + errors**2,
        "test_accuracy": test_acc,
        "train_time_s": time.time() - t0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
