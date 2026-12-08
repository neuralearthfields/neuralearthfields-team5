# Scale-diverse SIREN ensemble for WorldCover land-cover interpolation

This file is a self-contained spec for rebuilding our best Interpolator model. It can be handed to an
LLM (Claude, Gemini) as is. The reference code at the end reproduces our trained networks exactly: our
weights load into it and give identical logits.

## Task

- Input: a location `(lon, lat)` in degrees.
- Output: one of the 11 ESA WorldCover classes (codes 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100,
  mapped to class indices 0..10 in that order).
- Training data: `worldcover_train.parquet`, about 5.5M points, with columns `worldcover` (class code)
  and `geometry` (struct with `x` = lon, `y` = lat).
- Scoring: accuracy at held-out locations. The official test points lie about 2 km from training points.
- Submission: one ONNX file with input `coords` (float32 `[B, 2]`, lon/lat in degrees) and output
  `logits` (float32 `[B, 11]`; the class is the argmax). Training points must not be stored in the model.

## Idea in one paragraph

A single coordinate network (spherical-harmonic encoding + SIREN) saturates at about 72.5 % validation
accuracy. That is roughly what a 15-NN or a Gaussian kernel smoother with a 6 km bandwidth reaches on
the same points. Averaging several networks helps, because their errors differ, especially in gaps
between training points. The members' errors differ most when each one works at a **different spatial
scale**. We therefore train 7 copies of the same architecture that differ only in two things:

- the maximum spherical-harmonic degree L, which sets the input bandwidth (shortest wavelength about
  40,000 km / L);
- the sine frequency w0, which sets how quickly the layers compose finer detail.

Their softmax probabilities are averaged. Five scale-diverse members beat five random seeds of the best
configuration (72.84 % vs. 72.73 %), even though the scale members are weaker on their own. Seven of
them match an ensemble of 14 different architectures.

## Members

All members: 3 hidden layers × 512, Gabor-sine activation with s0 = 1.0, plain cross-entropy, same recipe.

| # | SH degree L | PE features (L+1)² | w0 | Parameters | Val (alone) |
|--:|--:|--:|--:|--:|--:|
| 1 | 20 | 441 | 1.0 | 0.76M | 71.92 % |
| 2 | 30 | 961 | 1.0 | 1.02M | 72.37 % |
| 3 | 39 | 1,600 | 1.0 | 1.35M | 72.51 % |
| 4 | 50 | 2,601 | 1.0 | 1.86M | 72.33 % |
| 5 | 60 | 3,721 | 1.0 | 2.44M | 71.69 % |
| 6 | 39 | 1,600 | 0.5 | 1.35M | 72.48 % |
| 7 | 39 | 1,600 | 2.0 | 1.35M | 72.41 % |

Ensemble total: 10.13M trainable parameters (10.17M stored values, counting the SH constants),
a 42.7 MB ONNX file. Members 1 and 5 are the weakest on their own,
but leaving them out costs accuracy. The extremes add the most diversity.

## One member, exactly

1. **Positional encoding:** real spherical harmonics Y_l^m for l = 0..L and all m, which gives (L+1)²
   features.
   - Fully normalised: each feature has mean square 1 over the sphere (√2 factor for m > 0).
   - Computed with the associated-Legendre recurrence so it stays stable in float32 up to L = 60.
   - Uses lat directly: cos(colatitude) = sin(lat), sin(colatitude) = cos(lat).
   - The encoding has no trainable parameters.
2. **Hidden layers:** three times `Linear(d_in, 512)` followed by the activation
   `a(z) = sin(w0 · z) · exp(-(s0 · z)²)` with s0 = 1.0, in all three layers.
   - This is a SIREN sine with a Gaussian window on the pre-activation, as in WIRE (Saragadam et al.
     2023, real-valued variant).
   - The window makes neurons respond only to pre-activations near 0.
3. **SIREN initialisation** (Sitzmann et al. 2020) of weights and biases:
   - first layer: U(-1/d_in, 1/d_in);
   - layers 2 and 3: U(-√(6/d_in)/w0, √(6/d_in)/w0).
4. **Head:** `Linear(512, 11)` with PyTorch's default initialisation.

## Training recipe (per member, independent)

- AdamW, lr 1e-3, weight decay 0.
- Linear warm-up for 500 steps, then cosine decay to 0 at the last step.
- Batch 16,384, sampled without replacement (a new random permutation each epoch).
- 20,000 steps on 4.1M points for the validated models; see "Final training" below.
- Cross-entropy on the 11 classes, no label smoothing, no dropout, no augmentation.
- The SH features are computed in float32 outside autocast. The network runs in bf16 autocast, and
  the loss is computed on float32 logits.
- `torch.manual_seed(0)` before building each member. Seeds hardly matter.
- Takes 4 to 9 minutes per member on one data-centre GPU (L = 60 is the slowest).

Training longer does **not** help. With the same schedule stretched to 40k steps, validation peaks at
72.19 %, against 72.51 % at 20k. The longer run overfits.

## Combining the members

```
p_i(x)    = softmax(member_i(x))           # [B, 11]
logits(x) = log( mean_i p_i(x) )           # exported output; class = argmax
```

This is an equal-weight probability average, with no learned weights and no stacking. All 7 members
live in one `nn.Module`, and the whole module is exported to one ONNX graph.

## Validation protocol and numbers

Our validation split:

- Holdout: a random 10 % of all 2°×2° lon/lat tiles (seed 0). These are gaps to interpolate across.
- Validation: a random 15 % of all points, drawn from outside those tiles (826k points, about ±0.05 pp).
- Training: the rest (4.10M points).

The official test file (2,655 points) is too small to rank variants: about ±0.9 pp.

| Model | Val | Holdout (gaps) | Official test file |
|---|--:|--:|--:|
| Baseline: one plain SIREN 3×512, L = 39, no Gabor window | 72.17 % | 67.33 % | 73.15 % |
| Best single member (L = 39, w0 = 1) | 72.51 % | 65.34 % | 73.94 % |
| 5 seeds of the best member | 72.73 % | 68.37 % | 73.63 % |
| **7-scale ensemble (this spec)** | **72.86 %** | 68.73 % | 73.67 % |
| 24 models (14 architectures + seeds + scales) | 72.89 % | 69.29 % | 73.97 % |

The ensemble's gain over the best single model is small on validation (+0.35 pp) but large in the
gaps (+3.4 pp). Single fine-scale members extrapolate wildly between data (L = 60 alone: 55.6 % in the
gaps), and the average cancels that.

Things we tried that did **not** beat this:

- One-vs-rest (11 binary networks, logits stacked): 72.45 % val, 63.0 % gaps.
- More seeds of one configuration instead of different scales.
- Longer training.
- Bigger or deeper single networks.
- A frozen, image-pretrained second branch.
- Locally adaptive kernel bandwidths (offline test): at most +0.1 pp over one global bandwidth.

## Final training (for the leaderboard)

Train every member on **all** points: no validation split, no holdout tiles, 5.50M points.

- The data grows by 1.34×. To keep the number of epochs, use about 27,000 steps instead of 20,000.
- This is an epoch-matching rule, not a tuned value. Everything else stays the same.

The ensemble we exported first (`outputs/ens_scales7/submission.zip`) still uses the 20k-step models
trained on the 4.10M-point training split.

## Reference implementation (PyTorch, exact)

Needs `torch`, `numpy`, `pyarrow`, and `onnx` / `onnxscript` for the export (torch >= 2.5 with
`dynamo=True`).

```python
import math
import zipfile

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import nn

CLASS_CODES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]  # WorldCover codes -> class 0..10


def load(path):
    """(lon, lat) float32 [N, 2] and class indices [N] from a WorldCover parquet file."""
    t = pq.read_table(path, columns=["worldcover", "geometry"])
    lon = pc.struct_field(t["geometry"], "x").to_numpy()
    lat = pc.struct_field(t["geometry"], "y").to_numpy()
    x = torch.from_numpy(np.column_stack((lon, lat)).astype("float32"))
    y = torch.from_numpy(np.searchsorted(CLASS_CODES, t["worldcover"].to_numpy()))
    return x, y


class SphericalHarmonics(nn.Module):
    """Real spherical harmonics Y_l^m, l = 0..L: (L+1)^2 features, each with mean square 1
    over the sphere. Fully normalised associated-Legendre recurrence (stable in float32)."""

    def __init__(self, L):
        super().__init__()
        c = torch.ones(L + 1, dtype=torch.float64)  # P_m^m = c_m sin(colat)^m
        for k in range(1, L + 1):
            c[k] = c[k - 1] * math.sqrt((2 * k + 1) / (2 * k))
        a = torch.zeros(L + 1, L + 1, dtype=torch.float64)
        ab = torch.zeros(L + 1, L + 1, dtype=torch.float64)
        for l in range(1, L + 1):
            for m in range(l):  # P_l^m = a (x P_{l-1}^m - b P_{l-2}^m)
                a[l, m] = math.sqrt((4 * l * l - 1) / (l * l - m * m))
                b = math.sqrt(max(0.0, ((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1)))
                ab[l, m] = a[l, m] * b
        scale = torch.full((L + 1,), math.sqrt(2.0), dtype=torch.float64)
        scale[0] = 1.0
        n = L + 1  # feature order: cos terms (l, 0 <= m <= l), then sin terms (l, 1 <= m <= l)
        idx = [l * n + m for l in range(n) for m in range(l + 1)]
        idx += [n * n + l * n + m for l in range(n) for m in range(1, l + 1)]
        self.L = L
        for name, t in dict(m=torch.arange(n), c=c, a=a, ab=ab, scale=scale).items():
            self.register_buffer(name, t.float(), persistent=False)
        self.register_buffer("idx", torch.tensor(idx), persistent=False)

    def forward(self, coords):  # coords [B, 2] = (lon, lat) in degrees
        lon, lat = torch.deg2rad(coords[:, 0:1]), torch.deg2rad(coords[:, 1:2])
        x, s = lat.sin(), lat.cos().clamp_min(0)  # cos and sin of the colatitude
        pmm = self.c * s.pow(self.m)
        eye = torch.eye(self.L + 1, device=coords.device, dtype=coords.dtype)
        prev2, prev1, rows = torch.zeros_like(pmm), torch.zeros_like(pmm), []
        for l in range(self.L + 1):
            cur = self.a[l] * x * prev1 - self.ab[l] * prev2 + eye[l] * pmm
            rows.append(cur)
            prev2, prev1 = prev1, cur
        p = torch.stack(rows, 1) * self.scale  # [B, l, m]
        mlon = (lon * self.m).unsqueeze(1)
        feats = torch.cat(((p * mlon.cos()).flatten(1), (p * mlon.sin()).flatten(1)), 1)
        return feats.index_select(1, self.idx)


class GaborSine(nn.Module):
    """sin(w0 z) * exp(-(s0 z)^2): a sine with a Gaussian window on the pre-activation."""

    def __init__(self, w0, s0):
        super().__init__()
        self.w0, self.s0 = w0, s0

    def forward(self, z):
        return torch.sin(self.w0 * z) * torch.exp(-((self.s0 * z) ** 2))


def siren_linear(d_in, d_out, w0, first):
    lin = nn.Linear(d_in, d_out)
    bound = 1 / d_in if first else math.sqrt(6 / d_in) / w0
    nn.init.uniform_(lin.weight, -bound, bound)
    nn.init.uniform_(lin.bias, -bound, bound)
    return lin


class Member(nn.Module):
    """SH(L) -> 3 x [Linear(512) -> GaborSine] -> Linear(11)."""

    def __init__(self, L, w0=1.0, s0=1.0, hidden=512, layers=3, n_classes=11):
        super().__init__()
        self.pe = SphericalHarmonics(L)
        dims = [(L + 1) ** 2] + [hidden] * layers
        mods = []
        for i in range(layers):
            mods += [siren_linear(dims[i], dims[i + 1], w0, first=i == 0), GaborSine(w0, s0)]
        self.net = nn.Sequential(*mods)
        self.head = nn.Linear(hidden, n_classes)  # default PyTorch init

    def forward(self, coords):
        return self.head(self.net(self.pe(coords)))


class Ensemble(nn.Module):
    """Average of the members' softmax probabilities; returns log(mean prob) as 'logits'."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, coords):
        return torch.stack([m(coords).softmax(1) for m in self.members]).mean(0).log()


MEMBERS = [dict(L=20), dict(L=30), dict(L=39), dict(L=50), dict(L=60),
           dict(L=39, w0=0.5), dict(L=39, w0=2.0)]


def train_member(member, x, y, steps=20_000, batch=16_384, lr=1e-3, warmup=500, device="cuda"):
    """x: [N, 2] float32 (lon, lat), y: [N] class index 0..10 (both on `device`)."""
    member.to(device).train()
    opt = torch.optim.AdamW(member.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / (steps - warmup))))
    n = len(y)
    perm, pos = torch.randperm(n, device=device), 0
    for _ in range(steps):
        if pos + batch > n:  # new epoch: sample without replacement
            perm, pos = torch.randperm(n, device=device), 0
        idx = perm[pos : pos + batch]
        pos += batch
        with torch.no_grad():
            feats = member.pe(x[idx])  # SH in float32, outside autocast
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = member.head(member.net(feats))
        loss = F.cross_entropy(logits.float(), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return member.eval()


def export_onnx(ensemble, path="model.onnx"):
    program = torch.onnx.export(
        ensemble.cpu().eval(), (torch.zeros(2, 2),),
        input_names=["coords"], output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True)
    program.save(path)


if __name__ == "__main__":
    x, y = load("worldcover_train.parquet")  # final model: all points
    x, y = x.cuda(), y.cuda()
    members = []
    for cfg in MEMBERS:
        torch.manual_seed(0)
        members.append(train_member(Member(**cfg), x, y, steps=27_000).cpu())
    export_onnx(Ensemble(members), "model.onnx")
    with zipfile.ZipFile("submission.zip", "w", zipfile.ZIP_STORED) as z:
        z.write("model.onnx", arcname="model.onnx")  # model.onnx must sit at the ZIP root
```

Sanity checks after rebuilding:

- On a random 15 % validation split, each member should reach about 71.7-72.5 % and the ensemble about
  72.8-72.9 %.
- `softmax(logits)` sums to 1, because it equals the members' mean probability.
- The ONNX output should match PyTorch to about 1e-4.

In our repository the same model is built by `train.py --degree L --gabor 1.0 [--w0 W]` per member
(see `sweeps/scales.txt`) and combined by `ensemble.py --runs ... --export`.
