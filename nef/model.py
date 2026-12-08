"""Model = PE + NN + linear head; build, load, predict, export to ONNX."""

import copy
import json
import math
import zipfile
from pathlib import Path

import onnx
import torch
from torch import nn

from nef.config import resolve
from nef.data import NUM_CLASSES
from nef.nets import NETS, siren_layer
from nef.pe import PES


class Model(nn.Module):
    """logits = head(Emb), Emb = net(pe(x)). Exported to ONNX as a whole."""

    def __init__(self, pe, net, head):
        super().__init__()
        self.pe, self.net, self.head = pe, net, head

    def embed(self, coords):
        return self.net(self.pe(coords))

    def forward(self, coords):
        return self.head(self.embed(coords))


class Branches(nn.Module):
    """Emb = [net(feats) | frozen(feats)]: a trainable network next to a fixed one."""

    def __init__(self, net, frozen):
        super().__init__()
        self.net, self.frozen = net, frozen.requires_grad_(False)

    def forward(self, feats):
        return torch.cat((self.net(feats), self.frozen(feats)), 1)


def frozen_encoder(run_dir, pe):
    """The NN of an image-pretrained encoder (pretrain.py run): (module, emb_dim), weights loaded."""
    run_dir = Path(run_dir)
    cfg = resolve(json.loads((run_dir / "summary.json").read_text()))
    pre_pe = PES[cfg["pe"]](cfg)
    if (type(pre_pe), pre_pe.out_dim, getattr(pre_pe, "satclip", None)) != (type(pe), pe.out_dim, getattr(pe, "satclip", None)):
        raise ValueError(f"{run_dir} was pretrained with another PE; the branches share PE features")
    net, emb_dim = NETS[cfg["net"]](pe, cfg)
    state = torch.load(run_dir / "encoder.pt", map_location="cpu")
    net.load_state_dict({k.removeprefix("net."): v for k, v in state.items() if k.startswith("net.")})
    return net.eval(), emb_dim


def build_model(cfg):
    """cfg: argparse namespace or summary.json dict."""
    cfg = resolve(cfg)
    pe = PES[cfg["pe"]](cfg)
    net, emb_dim = NETS[cfg["net"]](pe, cfg)
    if cfg["frozen_from"]:
        frozen, frozen_dim = frozen_encoder(cfg["frozen_from"], pe)
        net, emb_dim = Branches(net, frozen), emb_dim + frozen_dim
    n_out = 1 if cfg["ovr_class"] is not None else NUM_CLASSES  # one-vs-rest: one logit
    if cfg["siren_head"]:
        head = siren_layer(emb_dim, n_out, cfg["w0"], first=False)
    else:
        head = nn.Linear(emb_dim, n_out)
    return Model(pe, net, head)


class Ensemble(nn.Module):
    """Several trained models as one: multi-class members are averaged as probabilities
    (output: log of the mean probability); one-vs-rest members (one logit each, class given
    by `classes`) are stacked into [B, NUM_CLASSES] logits. Exported to ONNX as a whole."""

    def __init__(self, models, classes=None):
        super().__init__()
        self.models, self.classes = nn.ModuleList(models), classes
        if classes is not None and sorted(classes) != list(range(NUM_CLASSES)):
            raise ValueError(f"one-vs-rest needs exactly one member per class, got {classes}")

    def forward(self, coords):
        if self.classes is None:
            return torch.stack([m(coords).softmax(1) for m in self.models]).mean(0).log()
        logits = torch.cat([m(coords) for m in self.models], 1)
        return logits[:, torch.tensor(self.classes).argsort()]


def load_model(run_dir, device="cpu"):
    """Rebuild a run from outputs/<name>/summary.json and model.pt."""
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    model = build_model(summary)
    state = torch.load(run_dir / "model.pt", map_location=device)
    if all(k.split(".")[0].isdigit() for k in state):  # flat nn.Sequential from before nef/
        last = max(int(k.split(".")[0]) for k in state)
        state = {
            (f"head.{rest}" if int(i) == last else f"net.{int(i) - 1}.{rest}"): v
            for k, v in state.items()
            for i, rest in [k.split(".", 1)]
        }
    model.load_state_dict(state)
    return model.to(device).eval(), summary


def decide(logits):
    """Class index per row; a single logit (one-vs-rest member) gives 1 = the class, 0 = rest."""
    return (logits[:, 0] > 0).long() if logits.shape[1] == 1 else logits.argmax(1)


@torch.inference_mode()
def predict(model, coords, device=None, chunk=2**16):
    """Class index per (lon, lat) row, in chunks; result on the device of `coords`."""
    out = [decide(model(c.to(device) if device else c)).to(coords.device) for c in coords.split(chunk)]
    return torch.cat(out)


def stored_values(path):
    """P: weight tensors plus constant tensors in nodes, as the competition counts them."""
    graph = onnx.load(path, load_external_data=False).graph
    tensors = list(graph.initializer) + [
        a.t for n in graph.node for a in n.attribute if a.type == onnx.AttributeProto.TENSOR
    ]
    return sum(math.prod(t.dims) for t in tensors)


def export(model, out):
    """Write out/model.onnx and out/submission.zip (input coords, output logits)."""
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
