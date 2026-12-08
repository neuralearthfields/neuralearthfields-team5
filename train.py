"""Train logits = head(NN(PE(x))) on WorldCover, export ONNX, report both scores.

Usage:
    uv run python train.py --degree 20
    uv run python train.py --degree 40 --net mlp --steps 30000
    uv run python train.py --preset satclip --legendre-polys 40          # as in SatCLIP
    uv run python train.py --help                                          # all flags

Components: --pe (nef/pe.py), --net (nef/nets.py), --method (nef/methods.py).
Presets (nef/config.py) only change defaults; any flag given explicitly wins.
Evaluation: a fixed random val split (--val-frac of all points) and a spatial holdout
region (--holdout) are removed from training; the official 2,655-point test file is
scored too. E (train_errors_E) is counted on all training-file points, as in the
competition. For a final submission train with --val-frac 0 --holdout none.

Outputs land in outputs/<name>/: model.onnx, submission.zip, model.pt,
metrics.csv, summary.json.
"""

import json
import math
import time
from pathlib import Path

import torch

from nef.config import parse_args, run_name
from nef.data import load, split
from nef.methods import METHODS
from nef.model import build_model, decide, export, predict, stored_values


def main():
    args = parse_args()
    name = args.name or run_name(args)
    out = Path("outputs") / name
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"run {name} on {device}: {vars(args)}", flush=True)

    all_x, all_y = (t.to(device) for t in load(args.data / "worldcover_train.parquet"))
    parts = split(all_x.cpu(), args.val_frac, args.holdout, args.split_seed)
    train_x, train_y = all_x[parts["train"].to(device)], all_y[parts["train"].to(device)]
    evals = {k: (all_x[parts[k].to(device)], all_y[parts[k].to(device)]) for k in ("val", "holdout")}
    evals["test"] = tuple(t.to(device) for t in load(args.data / "worldcover_test.parquet"))
    sizes = {k: len(v) for k, v in parts.items()} | {"test": len(evals["test"][1])}
    print(", ".join(f"{v:,} {k}" for k, v in sizes.items()) + " points", flush=True)

    def target(y):  # one-vs-rest members are scored as binary classifiers
        return y if args.ovr_class is None else (y == args.ovr_class).long()

    def accuracies():
        return {
            k: (predict(model, x) == target(y)).float().mean().item() if len(y) else float("nan")
            for k, (x, y) in evals.items()
        }

    model = build_model(args).to(device)
    if args.init_from:  # pretrained PE + NN (pretrain.py); the head stays freshly initialised
        state = torch.load(Path(args.init_from) / "encoder.pt", map_location=device)
        missing, unexpected = model.load_state_dict(
            {k: v for k, v in state.items() if not k.startswith("head.")}, strict=False
        )
        assert not unexpected and all(k.startswith("head.") for k in missing), (missing, unexpected)
        print(f"initialised PE + NN from {args.init_from}", flush=True)
    method = METHODS[args.method](model, vars(args)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    pe_trainable = any(p.requires_grad for p in model.pe.parameters())
    print(f"PE dim: {model.pe.out_dim}, parameters: {n_params:,}", flush=True)

    params = list(model.parameters()) + list(method.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    warmup = min(500, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup
        if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )

    log = (out / "metrics.csv").open("w")
    log.write("step,train_loss,train_acc_batch,val_acc,holdout_acc,test_acc,lr,elapsed_s\n")
    n = len(train_y)
    perm, pos = torch.randperm(n, device=device), 0
    t0 = time.time()
    for step in range(1, args.steps + 1):
        if pos + args.batch_size > n:
            perm, pos = torch.randperm(n, device=device), 0
        idx = perm[pos : pos + args.batch_size]
        pos += args.batch_size
        x, y = train_x[idx], train_y[idx]
        with torch.set_grad_enabled(pe_trainable):
            feats = model.pe(x)  # float32, outside autocast
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, logits = method.loss(model, feats, y, step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            acc = accuracies()
            batch_acc = (decide(logits) == target(y)).float().mean().item()
            model.train()
            lr = sched.get_last_lr()[0]
            el = time.time() - t0
            print(
                f"step {step:6d}  loss {loss.item():.4f}  batch_acc {batch_acc:.4f}  "
                + "  ".join(f"{k} {v:.4f}" for k, v in acc.items())
                + f"  lr {lr:.2e}  {el:.0f}s",
                flush=True,
            )
            log.write(
                f"{step},{loss.item():.5f},{batch_acc:.5f},{acc['val']:.5f},{acc['holdout']:.5f},"
                f"{acc['test']:.5f},{lr:.3e},{el:.1f}\n"
            )
            log.flush()
    log.close()

    model.eval()
    torch.save(model.state_dict(), out / "model.pt")
    wrong = predict(model, all_x) != target(all_y)
    errors = int(wrong.sum())  # official E: all points of the training file
    acc = accuracies()
    export(model, out)
    P = stored_values(out / "model.onnx")
    summary = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "name": name,
        "pe_dim": model.pe.out_dim,
        "parameters": n_params,
        "stored_values_P": P,
        **{f"n_{k}": v for k, v in sizes.items()},
        **{f"{k}_accuracy": (None if math.isnan(v) else v) for k, v in acc.items()},
        "train_errors_E": errors,
        "train_accuracy": 1 - errors / len(all_y),
        "train_split_accuracy": 1 - wrong[parts["train"].to(device)].float().mean().item(),
        "efficiency_score": P + errors**2,
        "train_time_s": time.time() - t0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
