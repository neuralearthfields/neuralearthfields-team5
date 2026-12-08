"""Join several hand-in files into one file that averages their answers.

What it is for. Two networks that were trained in different ways make different mistakes. When their
class shares are averaged, part of those mistakes cancels. This program takes finished hand-in zips,
puts their networks side by side in one ONNX model and adds the averaging at the end. Nothing is
trained here, and no training point is stored. The result is still one model that turns coordinates
into class scores.

How the answer is formed, for every place
    shares of member i  =  softmax of that member's scores
    answer              =  log of the mean of all members' shares      (the class is the largest one)

Run it with the cluster's main Python, on the login node, it takes about a minute
    ~/.venvs/neuralearthfields/bin/python ensemble_zip.py outputs/a.zip outputs/b.zip --out outputs/ensemble_ab.zip

What it checks before it writes the file
- every member has the input `coords` and the output `logits`, one file `model.onnx`, the same operator set;
- the joined model passes the ONNX checker and keeps the hand-in rules (operator set at most 18, format at most 9);
- on 20,000 places the joined model gives the same numbers as the average worked out by hand from the members;
- how long the grader's 6.5 million places would take on one processor core.
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

NUM_CLASSES = 11
MAX_OPSET, MAX_IR = 18, 9
GRADER_PLACES = 5_504_940 + 1_000_000      # the training points and the hidden points
GRADER_BATCH = 8192
GRADER_LIMIT_S = 600.0


def read_member(path: Path) -> onnx.ModelProto:
    """The network inside one hand-in zip, after a check that it has the form this program can join."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if names != ["model.onnx"]:
            sys.exit(f"{path}: expected exactly one file model.onnx inside, found {names}")
        model = onnx.load_model_from_string(z.read("model.onnx"))
    graph = model.graph
    stored = {t.name for t in graph.initializer}
    inputs = [v.name for v in graph.input if v.name not in stored]
    outputs = [v.name for v in graph.output]
    if inputs != ["coords"] or outputs != ["logits"]:
        sys.exit(f"{path}: needs the input 'coords' and the output 'logits', found {inputs} and {outputs}")
    if len(model.functions) or len(graph.sparse_initializer):
        sys.exit(f"{path}: holds parts this program does not join (functions or sparse arrays)")
    for node in graph.node:
        if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in node.attribute):
            sys.exit(f"{path}: holds a nested graph, this program does not join those")
    if any(t.data_location == TensorProto.EXTERNAL for t in graph.initializer):
        sys.exit(f"{path}: keeps numbers outside model.onnx, this program does not join those")
    return model


def copy_member(model: onnx.ModelProto, tag: str, nodes: list, stored: list) -> str:
    """Copy one member's building blocks into the joined graph. Every name gets the tag in front, the shared input does not."""
    def new(name: str) -> str:
        return name if name in ("", "coords") else tag + name

    for tensor in model.graph.initializer:
        copy = TensorProto()
        copy.CopyFrom(tensor)
        copy.name = new(tensor.name)
        stored.append(copy)
    for node in model.graph.node:
        copy = onnx.NodeProto()
        copy.CopyFrom(node)
        copy.name = tag + node.name if node.name else ""
        del copy.input[:]
        copy.input.extend(new(name) for name in node.input)
        del copy.output[:]
        copy.output.extend(new(name) for name in node.output)
        nodes.append(copy)
    return new("logits")


def join(models: list[onnx.ModelProto]) -> onnx.ModelProto:
    opsets = [sorted((o.domain or "", int(o.version)) for o in m.opset_import) for m in models]
    if any(o != opsets[0] for o in opsets):
        sys.exit(f"the members use different operator sets, they cannot be joined: {opsets}")
    main = dict(opsets[0]).get("", 0)
    if not 13 <= main <= MAX_OPSET:
        sys.exit(f"the operator set of the members is {main}, this program needs 13 to {MAX_OPSET}")
    nodes, stored, shares = [], [], []
    for i, model in enumerate(models):
        scores = copy_member(model, f"m{i}_", nodes, stored)
        nodes.append(helper.make_node("Softmax", [scores], [f"m{i}_shares"], axis=1, name=f"m{i}_softmax"))
        shares.append(f"m{i}_shares")
    stored.append(numpy_helper.from_array(np.array(1.0 / len(models), dtype=np.float32), "ens_one_over_n"))
    stored.append(numpy_helper.from_array(np.array(1e-30, dtype=np.float32), "ens_floor"))     # keeps the log away from zero
    nodes.append(helper.make_node("Sum", shares, ["ens_sum"], name="ens_sum_node"))
    nodes.append(helper.make_node("Mul", ["ens_sum", "ens_one_over_n"], ["ens_mean"], name="ens_mean_node"))
    nodes.append(helper.make_node("Max", ["ens_mean", "ens_floor"], ["ens_safe"], name="ens_floor_node"))
    nodes.append(helper.make_node("Log", ["ens_safe"], ["logits"], name="ens_log_node"))
    graph = helper.make_graph(
        nodes, "average_of_members",
        [helper.make_tensor_value_info("coords", TensorProto.FLOAT, ["batch", 2])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", NUM_CLASSES])],
        initializer=stored,
    )
    joined = helper.make_model(graph, opset_imports=[helper.make_opsetid(d, v) for d, v in opsets[0]], producer_name="ensemble_zip")
    joined.ir_version = min(MAX_IR, max(int(m.ir_version) for m in models))
    onnx.checker.check_model(joined)
    return joined


def one_core_session(raw: bytes) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])


def softmax(scores: np.ndarray) -> np.ndarray:
    z = scores.astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Join hand-in zips into one that averages their class shares.")
    parser.add_argument("members", nargs="+", help="the hand-in zips to average, two or more")
    parser.add_argument("--out", required=True, help="the zip to write")
    parser.add_argument("--no-timing", action="store_true", help="skip the measurement of the grader time")
    args = parser.parse_args()
    paths = [Path(p) for p in args.members]
    out = Path(args.out)
    if out.resolve() in {p.resolve() for p in paths}:
        sys.exit("the output file must not be one of the members")

    models = [read_member(p) for p in paths]
    for p, m in zip(paths, models):
        numbers = sum(int(np.prod(t.dims)) for t in m.graph.initializer)
        print(f"member {p.name}: {len(m.graph.node)} building blocks, {numbers:,} stored numbers, format {m.ir_version}")
    joined = join(models)
    raw = joined.SerializeToString()
    numbers = sum(int(np.prod(t.dims)) for t in joined.graph.initializer)
    print(f"joined: {len(models)} members, {len(joined.graph.node)} building blocks, {numbers:,} stored numbers, "
          f"operator set {dict((o.domain or 'ai.onnx', o.version) for o in joined.opset_import)}, format {joined.ir_version}")

    # The joined model must give the same numbers as the average worked out by hand from the members.
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.uniform(-180, 180, 20_000), rng.uniform(-90, 90, 20_000)]).astype(np.float32)
    x[:6] = [[-180, -90], [180, 90], [0, 0], [180, 0], [0, 90], [0, -90]]
    member_scores = [one_core_session(m.SerializeToString()).run(["logits"], {"coords": x})[0] for m in models]
    by_hand = np.log(np.maximum(np.mean([softmax(s) for s in member_scores], axis=0), 1e-30))
    session = one_core_session(raw)
    got = session.run(["logits"], {"coords": x})[0]
    assert got.shape == (len(x), NUM_CLASSES) and got.dtype == np.float32, (got.shape, got.dtype)
    assert bool(np.isfinite(got).all()), "the joined model gives numbers that are not finite"
    gap = float(np.abs(got - by_hand).max())
    same = float((got.argmax(1) == by_hand.argmax(1)).mean())
    print(f"check against the average by hand at {len(x):,} places: largest difference {gap:.2e}, same class at {100 * same:.3f} %")
    if gap > 5e-3 or same < 0.9995:
        sys.exit("the joined model does not match the average by hand, nothing was written")
    small = session.run(["logits"], {"coords": x[:7]})[0]
    assert np.allclose(small, got[:7], atol=1e-3), "a small batch gives other numbers than a large one"
    classes = [s.argmax(1) for s in member_scores]
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            print(f"members {i} and {j} pick different classes at {100 * float((classes[i] != classes[j]).mean()):.2f} % of these random places")
    print(f"the average picks another class than member 0 at {100 * float((got.argmax(1) != classes[0]).mean()):.2f} % of them")

    if not args.no_timing:
        batches = [x[a:a + GRADER_BATCH] for a in range(0, 2 * GRADER_BATCH, GRADER_BATCH)]
        session.run(["logits"], {"coords": batches[0]})                       # warm-up, not timed
        rounds = 3
        c0 = time.process_time()
        for _ in range(rounds):
            for b in batches:
                session.run(["logits"], {"coords": b})
        per_place = (time.process_time() - c0) / rounds / (len(batches) * GRADER_BATCH)
        seconds = per_place * GRADER_PLACES
        note = "under" if seconds < GRADER_LIMIT_S else "OVER"
        print(f"grader time on one core of this machine: about {seconds:.0f} s for {GRADER_PLACES:,} places, {note} the documented limit of {GRADER_LIMIT_S:.0f} s")

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr("model.onnx", raw)
    replaced = out.exists()
    tmp.replace(out)
    print(f"written {out} | {out.stat().st_size / 1e6:.2f} MB" + (" | an older file of that name was replaced" if replaced else ""))


if __name__ == "__main__":
    main()
