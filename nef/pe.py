"""Positional encodings PE(x): (lon, lat) in degrees -> features.

Add a new PE: write an nn.Module with an `out_dim` attribute/property, a builder
`def build_xxx(cfg) -> module`, register it in PES and add its flags in add_args.
"""

import math

import torch
from torch import nn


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
        # degree l of every output feature (used e.g. by SASNet to group features into bands)
        self.register_buffer("feature_degree", (self.idx % (L + 1) ** 2) // (L + 1), persistent=False)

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


def build_sh(cfg):
    return SphericalHarmonics(cfg["degree"], satclip=cfg["sh"] == "satclip")


class LocalPlanar(nn.Module):
    """(lon, lat) -> (x, y) in [-1, 1]^2 over a small box, for regional tests where SH up to
    degree ~40 (wavelength ~1000 km) cannot resolve anything. Use with a SIREN whose first
    layer has a high frequency (--w0-initial 30) as the actual encoding."""

    def __init__(self, box):
        super().__init__()
        lon0, lon1, lat0, lat1 = box
        self.register_buffer("lo", torch.tensor([lon0, lat0]), persistent=False)
        self.register_buffer("span", torch.tensor([lon1 - lon0, lat1 - lat0]), persistent=False)
        self.out_dim = 2

    def forward(self, coords):
        return 2 * (coords - self.lo) / self.span - 1


def build_local(cfg):
    from nef.data import region_box

    return LocalPlanar(region_box(cfg["region"]))


PES = {"sh": build_sh, "local": build_local}


def add_args(p):
    g = p.add_argument_group("positional encoding")
    g.add_argument("--pe", choices=list(PES), default="sh")
    g.add_argument("--degree", type=int, default=20, help="SH: max degree L ((L+1)^2 features)")
    g.add_argument("--legendre-polys", type=int, help="SH, SatCLIP naming: N polys = --degree N-1")
    g.add_argument("--sh", choices=["ours", "satclip"], default="ours", help="SH convention")
    g.add_argument("--region", default="rhineland", help="local PE: box name (nef.data.REGIONS) or lon0,lon1,lat0,lat1")
