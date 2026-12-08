"""Training methods: how a batch turns into a loss.

A method is an nn.Module (so it may own extra trainable parts, e.g. auxiliary
heads; those are optimised but not exported) with

    loss(model, feats, y, step) -> (loss, logits)

where feats = model.pe(x) is already computed (float32), and the call runs under
autocast. `logits` are the exported model's predictions, used for batch accuracy.
Add a new method: subclass Method, register it in METHODS, add flags in add_args.
"""

import torch
import torch.nn.functional as F
from torch import nn

from nef.data import jitter


def sigreg(z, num_slices=256):
    """SIGReg (LeJEPA, Balestriero & LeCun 2025, reference listing): project z [N, D] onto
    random unit directions; per direction, the Epps-Pulley statistic (N-scaled, weighted L2
    distance between the empirical characteristic function and that of N(0, 1)); mean
    over directions. Zero iff every 1-D projection is standard normal."""
    A = torch.randn(z.shape[1], num_slices, device=z.device)
    A = A / A.norm(dim=0)
    t = torch.linspace(-5, 5, 17, device=z.device)
    phi = torch.exp(-0.5 * t**2)  # characteristic function of N(0, 1), also the weight
    xt = (z.float() @ A)[..., None] * t  # [N, slices, t]
    err = ((xt.cos().mean(0) - phi) ** 2 + xt.sin().mean(0) ** 2) * phi
    return (torch.trapezoid(err, t, dim=1) * len(z)).mean()


def fit_whitening(emb, k):
    """PCA-whitening fitted on emb: x -> (x - mu) @ W gives the top-k components, unit variance each."""
    mu = emb.mean(0)
    evals, evecs = torch.linalg.eigh(torch.cov((emb - mu).T.double()))
    top = evals.argsort(descending=True)[:k]
    return mu, (evecs[:, top] / evals[top].clamp_min(1e-12).sqrt()).float()


class Method(nn.Module):
    def __init__(self, model, cfg):
        super().__init__()
        self.cfg = cfg

    def loss(self, model, feats, y, step):
        raise NotImplementedError


class CrossEntropy(Method):
    """Plain cross-entropy on the logits (baseline)."""

    def loss(self, model, feats, y, step):
        logits = model.head(model.net(feats))
        return F.cross_entropy(logits.float(), y), logits


class Matryoshka(Method):
    """Cross-entropy averaged over nested prefixes of Emb, the shared head truncated to
    each prefix (weight-tied Matryoshka representation learning, Kusupati et al. 2022).
    With --net nested the prefixes are the scale groups: the coarse groups must predict
    on their own, finer groups only add what the coarser ones miss. If the net has a
    support gate, its logit is trained alongside with binary cross-entropy: the batch's
    training points against as many uniform points on the sphere (density-ratio NCE)."""

    def __init__(self, model, cfg):
        super().__init__(model, cfg)
        self.prefixes = getattr(model.net, "prefixes", None)
        if not self.prefixes:
            raise ValueError("matryoshka needs a network with prefixes (--net nested)")

    def loss(self, model, feats, y, step):
        emb = model.net(feats)
        w, b = model.head.weight, model.head.bias
        losses = [F.cross_entropy(F.linear(emb[:, :k], w[:, :k], b).float(), y) for k in self.prefixes]
        loss = torch.stack(losses).mean()
        support = getattr(model.net, "support", None)
        if support is not None:
            n = len(y)
            with torch.autocast(feats.device.type, enabled=False):  # SH in float32
                u = torch.rand(n, 2, device=feats.device)
                lon, lat = 360 * u[:, 0] - 180, torch.rad2deg(torch.asin(2 * u[:, 1] - 1))
                neg = model.pe(torch.stack((lon, lat), 1))
            logits = support(torch.cat((feats, neg))).float().squeeze(1)
            target = torch.cat((torch.ones(n), torch.zeros(n))).to(logits)
            loss = loss + F.binary_cross_entropy_with_logits(logits, target)
        return loss, model.head(emb)


class OneVsRest(Method):
    """Binary member of a one-vs-rest ensemble: one logit, BCE for class --ovr-class vs. all
    others. Eleven such runs (one per class) are combined by ensemble.py (argmax of logits)."""

    def __init__(self, model, cfg):
        super().__init__(model, cfg)
        if cfg["ovr_class"] is None:
            raise ValueError("--method ovr needs --ovr-class")

    def loss(self, model, feats, y, step):
        logits = model.head(model.net(feats))
        target = (y == self.cfg["ovr_class"]).float()
        return F.binary_cross_entropy_with_logits(logits[:, 0].float(), target), logits


class Multitask(Method):
    """Cross-entropy on the labels plus a LeJEPA-style image objective on dense, unlabelled
    image embeddings, trained jointly: z = proj(Emb(x_e)) predicts the PCA-whitened image
    embedding at x_e by MSE, and SIGReg keeps z isotropic Gaussian:
        CE + mt_weight * ((1 - lambda) * MSE + lambda * SIGReg).
    x_e is drawn uniformly inside the image fragment. Unlike a frozen pretrained encoder,
    Emb keeps the image information and still adapts to the labels; proj is not exported.
    --mt-pre-steps N: the first N steps train only the image objective (pretraining on the
    dense data), then labels and images together.
    --mt-targets: a file {"coords" [N, 2], "target" [N, K] (whitened), "fragment_km"}.
    """

    def __init__(self, model, cfg):
        super().__init__(model, cfg)
        d = torch.load(cfg["mt_targets"])
        self.register_buffer("e_coords", d["coords"].float(), persistent=False)
        self.register_buffer("e_target", d["target"].float(), persistent=False)
        self.fragment_km = float(d["fragment_km"])
        self.proj = nn.Linear(model.head.in_features, self.e_target.shape[1])

    def loss(self, model, feats, y, step):
        logits = model.head(model.net(feats))
        ce = F.cross_entropy(logits.float(), y) * (step > self.cfg["mt_pre_steps"])
        i = torch.randint(len(self.e_coords), (self.cfg["mt_batch"],), device=self.e_coords.device)
        with torch.autocast(feats.device.type, enabled=False):  # PE in float32
            fe = model.pe(jitter(self.e_coords[i], self.fragment_km))
        z = self.proj(model.net(fe)).float()
        lam = self.cfg["sigreg_weight"]
        image = (1 - lam) * (z - self.e_target[i]).square().mean() + lam * sigreg(z)
        return ce + self.cfg["mt_weight"] * image, logits


METHODS = {"ce": CrossEntropy, "matryoshka": Matryoshka, "multitask": Multitask, "ovr": OneVsRest}


def add_args(p):
    g = p.add_argument_group("training method")
    g.add_argument("--method", choices=list(METHODS), default="ce")
    g.add_argument("--ovr-class", type=int, help="ovr: class index 0-10 of this binary member")
    g.add_argument("--sigreg-weight", type=float, default=0.05,
                   help="lambda: SIGReg vs. MSE in the image objective (multitask, pretrain.py sigreg)")
    g.add_argument("--mt-targets", help="multitask: image-embedding targets file (see Multitask)")
    g.add_argument("--mt-weight", type=float, default=1.0, help="multitask: weight of the image objective")
    g.add_argument("--mt-batch", type=int, default=4096, help="multitask: image points per step")
    g.add_argument("--mt-pre-steps", type=int, default=0, help="multitask: first steps on the image objective only")
