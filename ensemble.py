"""Combine trained runs into one model: score it and optionally export it as one ONNX file.

Members are outputs/<run> directories (glob patterns). Multi-class members are averaged as
probabilities; one-vs-rest members (train.py --method ovr --ovr-class c, one per class)
are stacked into 11 logits and decided by argmax. Scores use the split of the first
member (all members must share it): val, holdout and the test file, each member alone and
the ensemble. The export holds only network weights, no data points.

Usage:
    uv run python ensemble.py --runs 'sh39_siren_h512x3_ce_*' --out outputs/ens_seeds
    uv run python ensemble.py --runs 'sh39_siren_h512x3_ovr*' --out outputs/ens_ovr --export
"""

import argparse
import json
from pathlib import Path

import torch

from nef.data import load, split
from nef.model import Ensemble, export, load_model, predict

SPLIT_KEYS = ("data", "val_frac", "holdout", "split_seed")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", nargs="+", required=True, help="run names or glob patterns in outputs/")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--export", action="store_true", help="write out/model.onnx and out/submission.zip")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dirs = sorted({d for pat in args.runs for d in Path("outputs").glob(pat) if (d / "model.pt").exists()})
    members = [load_model(d, device) for d in dirs]
    cfgs = [s for _, s in members]
    ref = {k: cfgs[0].get(k) for k in SPLIT_KEYS}
    other = [d.name for d, c in zip(dirs, cfgs, strict=True) if {k: c.get(k) for k in SPLIT_KEYS} != ref]
    if other:
        raise ValueError(f"trained on another split than {dirs[0].name} ({ref}): {other}")
    ovr = [c.get("ovr_class") for c in cfgs]
    classes = None if all(c is None for c in ovr) else ovr
    model = Ensemble([m for m, _ in members], classes).to(device).eval()
    print(f"{len(dirs)} members ({'one-vs-rest' if classes else 'multi-class, probability average'}): "
          f"{[d.name for d in dirs]}", flush=True)  # fmt: skip

    data = Path(ref["data"])
    x, y = load(data / "worldcover_train.parquet")
    parts = split(x, ref["val_frac"], ref["holdout"], ref["split_seed"])
    evals = {k: (x[parts[k]], y[parts[k]]) for k in ("val", "holdout")}
    evals["test"] = load(data / "worldcover_test.parquet")

    def scores(m, binary_class=None):
        out = {}
        for k, (xx, yy) in evals.items():
            target = yy if binary_class is None else (yy == binary_class).long()
            out[k] = (predict(m, xx, device).cpu() == target).float().mean().item() if len(yy) else None
        return out

    result = {"members": {}, "ensemble": scores(model), "one_vs_rest": classes is not None}
    for d, (m, c) in zip(dirs, members, strict=True):
        result["members"][d.name] = scores(m, c.get("ovr_class"))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ensemble.json").write_text(json.dumps(result, indent=2))

    def fmt(sc):
        return "  ".join(f"{k} {100 * v:.2f}" if v is not None else f"{k} –" for k, v in sc.items())

    for name, sc in result["members"].items():
        print(f"{name:<44} {fmt(sc)}" + ("  (binary)" if classes else ""))
    print(f"{'ENSEMBLE':<44} {fmt(result['ensemble'])}")
    if args.export:
        export(model, args.out)
        print(f"exported {args.out / 'model.onnx'}, {args.out / 'submission.zip'}")


if __name__ == "__main__":
    main()
