"""Pretrain the location encoder Emb = NN(PE(x)) on Sentinel-2 images (SatCLIP-style).

Stage 0 (cached in data/): images of the first --shards S2-100K shards -> frozen
    SSL4EO-S12 ResNet50 -> 2048-d embeddings (nef/images.py).
Stage 1 (this script), --objective
    clip:   CLIP loss between proj_loc(Emb(x)) and proj_img(e_img);
    sigreg: LeJEPA-style (Balestriero & LeCun 2025): z = proj_loc(Emb(x)) predicts the
            PCA-whitened image embedding (top --proj-dim components, so every direction of
            image variation counts equally) by MSE, plus SIGReg pushing z to an isotropic
            Gaussian, so z keeps variance in all directions instead of shrinking to the
            conditional mean: (1 - lambda) * MSE + lambda * SIGReg.
    The location x is drawn uniformly inside the 2.56 km image patch (augmentation).
    Images inside the holdout region are dropped; 10 % of the rest are set aside to
    report location -> image retrieval accuracy; encoder.pt is the best monitor step.
Stage 2: train.py <same model flags> --init-from outputs/<this run> fine-tunes on
    WorldCover with a fresh head, or --frozen-from outputs/<this run> adds the encoder
    as a frozen second branch.

Usage (model flags as in train.py; slurm/pretrain.sbatch runs stages 0-2):
    uv run python pretrain.py --degree 39 --shards 10
Writes outputs/<name>/encoder.pt (Model state dict, head untrained), metrics.csv, summary.json.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from nef.config import parse_args, run_name
from nef.data import jitter, region_mask
from nef.images import PATCH_KM, S2_DIR, embed
from nef.methods import fit_whitening, sigreg
from nef.model import build_model


def add_args(p):
    g = p.add_argument_group("image pretraining")
    g.add_argument("--s2-dir", type=Path, default=S2_DIR)
    g.add_argument("--shards", type=int, default=10, help="first N shards of 1,000 images each")
    g.add_argument("--pre-steps", type=int, default=2000)
    g.add_argument("--pre-batch", type=int, default=1024)
    g.add_argument("--pre-lr", type=float, default=1e-3)
    g.add_argument("--proj-dim", type=int, default=256)
    g.add_argument("--objective", choices=["clip", "sigreg"], default="clip")
    g.add_argument("--embed-only", action="store_true", help="only compute/cache the image embeddings")
    g.add_argument("--jitter", action=argparse.BooleanOptionalAction, default=True,
                   help="draw x uniformly inside the image patch")  # fmt: skip


def load_embeddings(args, device):
    """Embeddings of the first --shards shards; reuses any cache covering at least that many."""
    caches = {int(f.stem.split("_")[-1].removesuffix("shards")): f for f in args.data.glob("s2_emb_ssl4eo_moco_*shards.pt")}
    have = [n for n in caches if n >= args.shards]
    if have:
        cache = caches[min(have)]
    else:
        cache = args.data / f"s2_emb_ssl4eo_moco_{args.shards}shards.pt"
        print(f"embedding {args.shards} shards -> {cache}", flush=True)
        torch.save(embed(range(args.shards), device, args.s2_dir), cache)
    d = torch.load(cache)
    keep = d["patch_idx"] < args.shards * 1000  # shard k holds patches k*1000 .. k*1000+999
    print(f"using {int(keep.sum()):,} image embeddings from {cache}", flush=True)
    return {k: v[keep] for k, v in d.items()}


def main():
    args = parse_args(extend=add_args)
    name = args.name or f"pre_{run_name(args)}"
    out = Path("outputs") / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"pretrain {name} on {device}: {vars(args)}", flush=True)

    d = load_embeddings(args, device)
    if args.embed_only:
        return
    keep = ~region_mask(d["coords"], args.holdout, args.split_seed)
    coords, emb = d["coords"][keep].to(device), d["emb"][keep].to(device)
    perm = torch.randperm(len(coords), generator=torch.Generator().manual_seed(0)).to(device)
    n_mon = len(coords) // 10
    mon, tr = perm[:n_mon], perm[n_mon:]
    print(f"{len(d['coords']):,} images, {int((~keep).sum()):,} in holdout dropped, "
          f"{len(tr):,} train / {n_mon:,} monitor", flush=True)  # fmt: skip

    model = build_model(args).to(device)
    emb_dim = model.head.in_features
    proj_loc = nn.Linear(emb_dim, args.proj_dim).to(device)
    params = [*model.pe.parameters(), *model.net.parameters(), *proj_loc.parameters()]
    if args.objective == "clip":
        proj_img = nn.Linear(emb.shape[1], args.proj_dim).to(device)
        logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=device))
        params += [*proj_img.parameters(), logit_scale]
    else:  # fixed targets; whitening fitted on the pretraining images only
        mu, W = fit_whitening(emb[tr], args.proj_dim)
        target = (emb - mu) @ W
    opt = torch.optim.AdamW(params, lr=args.pre_lr)
    warmup = min(200, args.pre_steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup
        if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, args.pre_steps - warmup))),
    )

    def z_loc(x):
        return F.normalize(proj_loc(model.embed(x)), dim=-1)

    def z_img(i):
        return F.normalize(proj_img(emb[i]) if args.objective == "clip" else target[i], dim=-1)

    @torch.inference_mode()
    def retrieval(idx):
        """Top-1 / top-5 accuracy: location -> its own image among `idx`."""
        model.eval()
        sim = z_loc(coords[idx]) @ z_img(idx).T
        model.train()
        ranks = (sim > sim.diagonal()[:, None]).sum(1)
        return (ranks < 1).float().mean().item(), (ranks < 5).float().mean().item()

    log = (out / "metrics.csv").open("w")
    log.write("step,loss,mon_top1,mon_top5,train_top1,lr,elapsed_s\n")
    best = (-1.0, 0, None)  # (monitor top1, step, encoder state)
    pos, order, t0 = 0, tr[torch.randperm(len(tr), device=device)], time.time()
    batch = min(args.pre_batch, len(tr))
    for step in range(1, args.pre_steps + 1):
        if pos + batch > len(order):
            pos, order = 0, tr[torch.randperm(len(tr), device=device)]
        i = order[pos : pos + batch]
        pos += batch
        x = jitter(coords[i], PATCH_KM) if args.jitter else coords[i]
        if args.objective == "clip":
            logits = logit_scale.exp().clamp(max=100) * z_loc(x) @ z_img(i).T
            labels = torch.arange(len(i), device=device)
            loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        else:
            z = proj_loc(model.embed(x))
            lam = args.sigreg_weight
            loss = (1 - lam) * (z - target[i]).square().mean() + lam * sigreg(z)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0 or step == args.pre_steps:
            m1, m5 = retrieval(mon)
            t1, _ = retrieval(tr[:n_mon])
            el = time.time() - t0
            print(f"step {step:5d}  loss {loss.item():.4f}  monitor top1 {m1:.4f} top5 {m5:.4f}  "
                  f"train top1 {t1:.4f}  (chance {1 / n_mon:.4f})  {el:.0f}s", flush=True)  # fmt: skip
            log.write(f"{step},{loss.item():.5f},{m1:.5f},{m5:.5f},{t1:.5f},{sched.get_last_lr()[0]:.3e},{el:.1f}\n")
            log.flush()
            if m1 > best[0]:
                best = (m1, step, {k: v.detach().clone() for k, v in model.state_dict().items()})
    log.close()

    torch.save(best[2], out / "encoder.pt")
    print(f"encoder.pt = step {best[1]} (best monitor top1 {best[0]:.4f})", flush=True)
    summary = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "name": name,
        "n_images": len(d["coords"]),
        "n_pretrain": len(tr),
        "n_monitor": n_mon,
        "monitor_top1": m1,
        "monitor_top5": m5,
        "train_top1": t1,
        "final_loss": loss.item(),
        "best_step": best[1],
        "best_monitor_top1": best[0],
        "pretrain_time_s": time.time() - t0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
