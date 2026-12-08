"""Networks NN: PE features [B, in_dim] -> embedding Emb [B, emb_dim].

Add a new network: write `def build_xxx(pe, cfg) -> (module, emb_dim)` (pe: the
positional-encoding module, input width pe.out_dim), register it in NETS and add its
flags in add_args. The linear head on top of Emb is built in nef.model, so networks
never see the number of classes.
"""

import argparse
import itertools
import math

import torch
import torch.nn.functional as F
from torch import nn


class Sine(nn.Module):
    """sin(w0 x), or with h_siren sin(w0 sinh(2x)) (H-SIREN, Gao & Jaiman 2024; first layer only).

    With s0 > 0 the sine is multiplied by a Gaussian window exp(-(s0 x)^2): a real Gabor
    wavelet (idea of WIRE, Saragadam et al. 2023), so each neuron responds only to
    pre-activations near 0 instead of oscillating everywhere. WIRE uses a complex Gabor
    exp(i w0 x - |s0 x|^2); here the sine is kept, so only the window differs from SIREN.
    s0 may be a tensor with one value per neuron (a mix of global and local neurons).
    """

    def __init__(self, w0, h_siren=False, s0=0.0):
        super().__init__()
        self.w0, self.h_siren = w0, h_siren
        s0 = torch.as_tensor(s0, dtype=torch.float32)
        self.windowed = bool(s0.any())
        self.register_buffer("s0", s0, persistent=False)

    def forward(self, x):
        y = torch.sin(self.w0 * (torch.sinh(2 * x) if self.h_siren else x))
        return y * torch.exp(-((self.s0 * x) ** 2)) if self.windowed else y

    def extra_repr(self):
        s0 = f"{self.s0.item():g}" if self.s0.dim() == 0 else f"{self.s0.min():g}..{self.s0.max():g}"
        return f"w0={self.w0}, h_siren={self.h_siren}, s0={s0}"


def siren_layer(dim_in, dim_out, w0, first):
    """Linear layer with SIREN init (Sitzmann et al. 2020, as in SatCLIP's SirenNet)."""
    layer = nn.Linear(dim_in, dim_out)
    bound = 1 / dim_in if first else math.sqrt(6 / dim_in) / w0
    nn.init.uniform_(layer.weight, -bound, bound)
    nn.init.uniform_(layer.bias, -bound, bound)
    return layer


def build_mlp(pe, cfg):
    dims = [pe.out_dim] + [cfg["hidden"]] * cfg["layers"]
    layers = []
    for d_in, d_out in itertools.pairwise(dims):
        layers += [nn.Linear(d_in, d_out), nn.ReLU()]
        if cfg["dropout"]:
            layers.append(nn.Dropout(cfg["dropout"]))
    return nn.Sequential(*layers), dims[-1]


def siren_stack(in_dim, cfg):
    """Per hidden layer: (SIREN-initialised linear, Sine). Shared by siren, resiren, sasnet."""
    dims = [in_dim] + [cfg["hidden"]] * cfg["layers"]
    w0_first = cfg["w0_initial"] or cfg["w0"]
    linears, acts = [], []
    for i, (d_in, d_out) in enumerate(itertools.pairwise(dims)):
        w = w0_first if i == 0 else cfg["w0"]
        linears.append(siren_layer(d_in, d_out, w, first=i == 0))
        s0 = cfg["gabor"]
        if cfg["gabor_min"] is not None:  # one window per neuron, spread over the layer
            s0 = torch.linspace(cfg["gabor_min"], cfg["gabor"], d_out)
        acts.append(Sine(w, h_siren=cfg["h_siren"] and i == 0, s0=s0))
    return linears, acts, dims[-1]


def build_siren(pe, cfg):
    linears, acts, out_dim = siren_stack(pe.out_dim, cfg)
    layers = []
    for lin, act in zip(linears, acts, strict=True):
        layers += [lin, act]
        if cfg["dropout"]:
            layers.append(nn.Dropout(cfg["dropout"]))
    return nn.Sequential(*layers), out_dim


class ReSiren(nn.Module):
    """Residual SIREN (Dollinger et al. 2025, Climplicit; code: ecovision-uzh/climplicit,
    src/models/components/loc_encoder.py). The residual joins pre-activations, before
    the sine: g_j = (h_j + g_{j-1}) / 2, z_{j+1} = sin(w0 g_j). The first layer has no
    residual; g_j (not h_j) is passed on, so earlier layers decay geometrically.
    """

    def __init__(self, linears, acts, dropout):
        super().__init__()
        self.linears, self.acts = nn.ModuleList(linears), nn.ModuleList(acts)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x):
        g = None
        for lin, act in zip(self.linears, self.acts, strict=True):
            h = lin(x)
            g = h if g is None or g.shape != h.shape else (h + g) / 2
            x = self.dropout(act(g))
        return x


def build_resiren(pe, cfg):
    linears, acts, out_dim = siren_stack(pe.out_dim, cfg)
    return ReSiren(linears, acts, cfg["dropout"]), out_dim


class SASNet(nn.Module):
    """Spatially-adaptive sinusoidal network on SH features (idea of Feng et al. 2026,
    code: github.com/Fengyee/SASNet_inr, sasnet/models/sasnet.py).

    As in SASNet: a frozen frequency embedding (here: the SH features) whose high-frequency
    bands are gated by masks M(x) in [0, 1] (low band always on), and every sine layer's
    output split into `groups` contiguous neuron groups, each gated by one mask, applied
    after the sine. Masks come from one decoder Linear -> ReLU(48) -> Linear -> sigmoid
    (default init, masks start near 0.5); no extra loss term (as in the released code).
    Changed: the decoder reads the SH features of degree <= mask_degree instead of a hash
    grid, so masks are smooth fields; SH bands are equal-width degree ranges above
    low_degree instead of bands of max |frequency|.
    """

    def __init__(self, feature_degree, linears, acts, dropout, low_degree, bands, groups, mask_degree):
        super().__init__()
        self.linears, self.acts = nn.ModuleList(linears), nn.ModuleList(acts)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.bands, self.groups = bands, groups
        L = int(feature_degree.max())
        if not 0 <= low_degree < L or not 0 <= mask_degree <= L:
            raise ValueError(f"need 0 <= low_degree < {L} and 0 <= mask_degree <= {L}")
        for lin in linears:
            if lin.out_features % groups:
                raise ValueError(f"hidden width {lin.out_features} not divisible by {groups} groups")
        # band of each SH feature: 0 = low (mask fixed to 1), 1..bands = equal-width degree bands
        high = (feature_degree - low_degree - 1).clamp_min(0) * bands // (L - low_degree)
        band = torch.where(feature_degree <= low_degree, 0, high + 1)
        self.register_buffer("band", band, persistent=False)
        self.register_buffer("mask_in", (feature_degree <= mask_degree).nonzero().squeeze(1), persistent=False)
        self.n_masks = bands + groups * len(linears)
        self.decoder = nn.Sequential(
            nn.Linear(len(self.mask_in), 48), nn.ReLU(), nn.Linear(48, self.n_masks), nn.Sigmoid()
        )

    def forward(self, feats):
        masks = self.decoder(feats.index_select(1, self.mask_in))
        band_masks = torch.cat((torch.ones_like(masks[:, :1]), masks[:, : self.bands]), 1)
        x = feats * band_masks.index_select(1, self.band)
        hidden = masks[:, self.bands :].unflatten(1, (len(self.linears), self.groups))
        for i, (lin, act) in enumerate(zip(self.linears, self.acts, strict=True)):
            h = act(lin(x))
            x = self.dropout((h.unflatten(1, (self.groups, -1)) * hidden[:, i, :, None]).flatten(1))
        return x


def build_sasnet(pe, cfg):
    if not hasattr(pe, "feature_degree"):
        raise ValueError("sasnet needs a PE with feature_degree (spherical harmonics)")
    linears, acts, out_dim = siren_stack(pe.out_dim, cfg)
    net = SASNet(
        pe.feature_degree, linears, acts, cfg["dropout"],
        cfg["sas_low_degree"], cfg["sas_bands"], cfg["sas_groups"], cfg["sas_mask_degree"],
    )  # fmt: skip
    return net, out_dim


class NestedSiren(nn.Module):
    """SIREN whose neurons form nested scale groups (Matryoshka over spatial scale).

    Every layer is split into equal groups g = 0..G-1. In the first layer group g sees only
    SH features of degree <= degrees[g]; in later layers it sees only groups <= g of the
    layer before (block lower-triangular weights). So the first k groups of Emb depend
    only on SH degree <= degrees[k-1]: every prefix of Emb is a coarser model of its own,
    and finer groups can build on coarser ones but not the other way round. `prefixes`
    are the prefix widths used by --method matryoshka. Weights keep the baseline's SIREN
    init and are masked in forward (masked entries stay zero but still count in P).

    With `support` (a net PE features -> 1 logit), all groups but the coarsest are scaled
    in Emb by a support gate s(x) = sigmoid(SUPPORT_TEMP * logit(x)), detached here. The
    logit is trained by --method matryoshka to tell training points from uniform points
    on the sphere (log density ratio), so s ~ 1 near data and ~ 0 in gaps (and at sea):
    there only the coarse scale predicts.
    """

    SUPPORT_TEMP = 4.0  # land: logit ~ log(1 / land fraction) ~ 1.2 -> s ~ 0.99

    def __init__(self, feature_degree, linears, acts, dropout, degrees, support=None):
        super().__init__()
        self.linears, self.acts = nn.ModuleList(linears), nn.ModuleList(acts)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        G = len(degrees)
        group_in = torch.searchsorted(torch.tensor(degrees), feature_degree)  # first cutoff >= degree
        for i, lin in enumerate(linears):
            if lin.out_features % G:
                raise ValueError(f"hidden width {lin.out_features} not divisible by {G} groups")
            group_out = torch.arange(lin.out_features) // (lin.out_features // G)
            self.register_buffer(f"mask{i}", (group_in[None] <= group_out[:, None]).float(), persistent=False)
            group_in = group_out
        width = linears[-1].out_features
        self.prefixes = [width // G * (g + 1) for g in range(G)]
        self.support = support

    def forward(self, feats):
        x = feats
        for i, (lin, act) in enumerate(zip(self.linears, self.acts, strict=True)):
            x = self.dropout(act(F.linear(x, lin.weight * getattr(self, f"mask{i}"), lin.bias)))
        if self.support is None:
            return x
        gate = torch.sigmoid(self.SUPPORT_TEMP * self.support(feats).float()).detach().to(x.dtype)
        k = self.prefixes[0]
        return torch.cat((x[:, :k], x[:, k:] * gate), 1)


def build_nested(pe, cfg):
    if not hasattr(pe, "feature_degree"):
        raise ValueError("nested needs a PE with feature_degree (spherical harmonics)")
    G, L = cfg["nested_groups"], int(pe.feature_degree.max())
    degrees = [math.ceil((L + 1) * (g + 1) / G) - 1 for g in range(G)]  # equal degree ranges
    linears, acts, out_dim = siren_stack(pe.out_dim, cfg)
    support = None
    if cfg["support_gate"]:  # small SIREN 3x256 -> 1 logit, same init as the main stack
        lin, act, dim = siren_stack(pe.out_dim, {**cfg, "hidden": 256, "layers": 3, "gabor": 0.0, "gabor_min": None})
        support = nn.Sequential(*itertools.chain(*zip(lin, act)), nn.Linear(dim, 1))
    net = NestedSiren(pe.feature_degree, linears, acts, cfg["dropout"], degrees, support)
    return net, out_dim


NETS = {
    "siren": build_siren, "resiren": build_resiren, "sasnet": build_sasnet,
    "nested": build_nested, "mlp": build_mlp,
}  # fmt: skip


def add_args(p):
    g = p.add_argument_group("network")
    g.add_argument("--net", "--network", dest="net", choices=list(NETS), default="siren")
    g.add_argument("--hidden", type=int, default=512)
    g.add_argument("--layers", type=int, default=3, help="number of hidden layers")
    g.add_argument("--dropout", type=float, default=0.0, help="after each hidden layer")
    g.add_argument("--w0", type=float, default=1.0, help="SIREN frequency")
    g.add_argument("--w0-initial", type=float, help="SIREN frequency of the first layer (default w0)")
    g.add_argument("--h-siren", action=argparse.BooleanOptionalAction, default=False,
                   help="first layer sin(w0 sinh(2x)) (H-SIREN, as Climplicit)")  # fmt: skip
    g.add_argument("--gabor", type=float, default=0.0, metavar="S0",
                   help="Gaussian window exp(-(S0 x)^2) on every sine (WIRE-like Gabor); 0 = off")  # fmt: skip
    g.add_argument("--gabor-min", type=float, metavar="S0",
                   help="per-neuron windows: s0 spread linearly from this to --gabor in each layer "
                        "(0 = some pure-sine, global neurons)")  # fmt: skip
    g = p.add_argument_group("sasnet")
    g.add_argument("--sas-low-degree", type=int, default=9, help="SH degrees <= this are never masked")
    g.add_argument("--sas-bands", type=int, default=4, help="masked SH bands above the low degrees")
    g.add_argument("--sas-groups", type=int, default=8, help="neuron groups (masks) per sine layer")
    g.add_argument("--sas-mask-degree", type=int, default=9, help="SH degrees fed to the mask decoder")
    g = p.add_argument_group("nested")
    g.add_argument("--nested-groups", type=int, default=4,
                   help="scale groups per layer; group g sees SH degrees <= (g+1)/G of the max")  # fmt: skip
    g.add_argument("--support-gate", action=argparse.BooleanOptionalAction, default=False,
                   help="scale all but the coarsest group by a learned data-support gate "
                        "(trained by --method matryoshka against uniform points)")  # fmt: skip
