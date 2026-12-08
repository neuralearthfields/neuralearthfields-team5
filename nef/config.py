"""Command-line flags, presets and run names.

Every component adds its own flags (pe.add_args, nets.add_args, methods.add_args);
a run's full config is the flat dict of all flags, saved to summary.json.
"""

import argparse
import hashlib
import json
from pathlib import Path

from nef import methods, nets, pe

PRESETS = {
    # SatCLIP location encoder (github.com/microsoft/satclip, location_encoder.py):
    # its SH convention, SirenNet(w0=1, w0_initial=30, dropout=True -> p=0.5) with a
    # SIREN-initialised linear last layer, capacity 256, 2 hidden layers.
    "satclip": dict(
        sh="satclip", net="siren", hidden=256, layers=2,
        w0=1.0, w0_initial=30.0, siren_head=True, dropout=0.5,
    ),
}  # fmt: skip

RENAMED = {"network": "net"}  # old summary.json keys -> current flag names
LEGACY = {"val_frac": 0.0, "holdout": "none"}  # runs from before the split trained on all points


def make_parser():
    p = argparse.ArgumentParser(description="logits = head(NN(PE(x)))")
    p.add_argument("--preset", choices=list(PRESETS), help="sets defaults; explicit flags win")
    pe.add_args(p)
    nets.add_args(p)
    g = p.add_argument_group("head")
    g.add_argument("--siren-head", action=argparse.BooleanOptionalAction, default=False,
                   help="SIREN init for the linear output layer (as SatCLIP)")  # fmt: skip
    methods.add_args(p)
    g = p.add_argument_group("data / evaluation split (fixed by --split-seed, not --seed)")
    g.add_argument("--data", type=Path, default=Path("data"))
    g.add_argument("--val-frac", type=float, default=0.15, help="random val split, fraction of all points")
    g.add_argument("--holdout", default="blocks:2:0.1",
                   help="spatial holdout: 'blocks:SIZE:FRAC' (random FRAC of SIZE° tiles), "
                        "region name (nef.data.REGIONS), 'lon0,lon1,lat0,lat1' or none")  # fmt: skip
    g.add_argument("--split-seed", type=int, default=0)
    g = p.add_argument_group("training")
    g.add_argument("--steps", type=int, default=20000)
    g.add_argument("--batch-size", type=int, default=16384)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--weight-decay", type=float, default=0.0)
    g.add_argument("--eval-every", type=int, default=1000)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--init-from", help="start PE+NN from outputs/<run>/encoder.pt (pretrain.py)")
    g.add_argument("--frozen-from", help="add the encoder NN of outputs/<run>/encoder.pt (pretrain.py) as a "
                                         "frozen second branch: Emb = [NN(PE(x)) | frozen NN(PE(x))]")  # fmt: skip
    g.add_argument("--name", default=None, help="run name (default: settings + config hash)")
    return p


def parse_args(argv=None, extend=None):
    """extend(parser): optional hook that adds script-specific flags (e.g. pretrain.py)."""
    p = make_parser()
    if extend:
        extend(p)
    preset = p.parse_known_args(argv)[0].preset
    if preset:
        p.set_defaults(**PRESETS[preset])
    args = p.parse_args(argv)
    if args.legendre_polys is not None:
        args.degree = args.legendre_polys - 1
    del args.legendre_polys  # --degree is the single source of truth
    return args


def resolve(cfg):
    """Namespace or summary.json dict -> full config dict; options added later get defaults."""
    if isinstance(cfg, argparse.Namespace):
        given = dict(vars(cfg))
    else:
        given = {**LEGACY, **cfg}
    for old, new in RENAMED.items():
        if old in given and new not in given:
            given[new] = given.pop(old)
    return {**vars(make_parser().parse_args([])), **given}


def run_name(args):
    """Readable prefix + hash of every setting, so variants never overwrite each other."""
    cfg = {k: v for k, v in vars(args).items() if k not in ("name", "data", "eval_every")}
    digest = hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:6]
    prefix = args.preset or (f"sh{args.degree}" if args.pe == "sh" else args.pe)
    tag = args.method + (str(args.ovr_class) if args.ovr_class is not None else "")
    tag += ("_pre" if args.init_from else "") + ("_frz" if args.frozen_from else "")
    return f"{prefix}_{args.net}_h{args.hidden}x{args.layers}_{tag}_{digest}"
