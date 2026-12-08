"""Join one network per strip of longitude into one hand-in file.

What it is for. One wave network cannot remember 5.5 million labels. So the globe is cut into strips of
longitude with the same number of training points each, and every strip gets its own wave network that
learns only the labels of its strip. This program puts those networks into one ONNX model. The model
looks at the longitude of a place, finds its strip, and lets that strip's network answer.

It is still only networks. There is no table of labels, no grid of stored values and no stored point in it.
The only extra numbers are the cuts between the strips, 15 numbers for 16 strips.

Two ways to join, the answers are the same
    routed   every place is sent to its own network only. Fast, the time does not grow with the number of strips.
    masked   every network answers every place and the wrong ones are multiplied by zero. Slower, but it uses
             only the simplest operators. Kept as a fallback.

Run it with the cluster's main Python
    ~/.venvs/neuralearthfields/bin/python regional_zip.py --cuts outputs/strips_16.json \
        --members "outputs/implicit_random_learned_512x5_reg{k:02d}of16.zip" --out outputs/regional_16.zip \
        --check data/worldcover_train.parquet --threads 16

What it checks before it writes the file
- every member has the input `coords` and the output `logits`, one file `model.onnx`, the same operator set;
- the joined model passes the ONNX checker and keeps the hand-in rules (operator set at most 18, format at most 9);
- on 20,000 places, and right at every cut, it gives the same numbers as the right member asked alone;
- with --check, every training point is asked and the wrong labels are counted, in all and per strip.
"""
from __future__ import annotations

import argparse
import json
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
CLASS_CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100])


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


def copy_member(model: onnx.ModelProto, tag: str, nodes: list, stored: list, input_name: str) -> str:
    """Copy one member's building blocks into the joined graph. Every name gets the tag in front. The member reads its places from `input_name`."""
    def new(name: str) -> str:
        if name == "":
            return ""
        return input_name if name == "coords" else tag + name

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


def const(name: str, values) -> TensorProto:
    return numpy_helper.from_array(np.asarray(values), name)


def join_routed(models: list[onnx.ModelProto], cuts: np.ndarray) -> tuple[list, list]:
    """Every place goes to the network of its own strip, and the answers are put back in the order of the places."""
    nodes, stored = [], []
    stored += [const("g_col0", np.array(0, dtype=np.int64)), const("g_cuts", cuts.astype(np.float32)),
               const("g_axis1", np.array([1], dtype=np.int64)), const("g_flat", np.array([-1], dtype=np.int64)),
               const("g_first", np.array([0], dtype=np.int64)), const("g_classes", np.array([NUM_CLASSES], dtype=np.int64))]
    nodes.append(helper.make_node("Gather", ["coords", "g_col0"], ["g_lon"], axis=1, name="g_lon_node"))            # [B]
    nodes.append(helper.make_node("Unsqueeze", ["g_lon", "g_axis1"], ["g_lon_col"], name="g_lon_col_node"))         # [B, 1]
    nodes.append(helper.make_node("GreaterOrEqual", ["g_lon_col", "g_cuts"], ["g_past"], name="g_past_node"))       # [B, K-1]
    nodes.append(helper.make_node("Cast", ["g_past"], ["g_past_int"], to=TensorProto.INT64, name="g_past_int_node"))
    nodes.append(helper.make_node("ReduceSum", ["g_past_int", "g_axis1"], ["g_strip"], keepdims=0, name="g_strip_node"))   # [B], the strip of each place
    scores, rows = [], []
    for i, model in enumerate(models):
        stored.append(const(f"g_k{i}", np.array(i, dtype=np.int64)))
        nodes.append(helper.make_node("Equal", ["g_strip", f"g_k{i}"], [f"g_is{i}"], name=f"g_is{i}_node"))
        nodes.append(helper.make_node("NonZero", [f"g_is{i}"], [f"g_where{i}"], name=f"g_where{i}_node"))           # [1, n]
        nodes.append(helper.make_node("Reshape", [f"g_where{i}", "g_flat"], [f"g_rows{i}"], name=f"g_rows{i}_node"))  # [n]
        nodes.append(helper.make_node("Gather", ["coords", f"g_rows{i}"], [f"g_in{i}"], axis=0, name=f"g_in{i}_node"))  # [n, 2]
        scores.append(copy_member(model, f"r{i}_", nodes, stored, f"g_in{i}"))
        rows.append(f"g_rows{i}")
    nodes.append(helper.make_node("Concat", scores, ["g_scores"], axis=0, name="g_scores_node"))                   # [B, 11], strip by strip
    nodes.append(helper.make_node("Concat", rows, ["g_rows"], axis=0, name="g_rows_node"))                         # [B], where each row belongs
    nodes.append(helper.make_node("Unsqueeze", ["g_rows", "g_axis1"], ["g_rows_col"], name="g_rows_col_node"))     # [B, 1]
    nodes.append(helper.make_node("Shape", ["coords"], ["g_shape"], name="g_shape_node"))
    nodes.append(helper.make_node("Gather", ["g_shape", "g_first"], ["g_batch"], axis=0, name="g_batch_node"))     # [1]
    nodes.append(helper.make_node("Concat", ["g_batch", "g_classes"], ["g_out_shape"], axis=0, name="g_out_shape_node"))
    nodes.append(helper.make_node("ConstantOfShape", ["g_out_shape"], ["g_blank"], name="g_blank_node",
                                  value=helper.make_tensor("g_blank_value", TensorProto.FLOAT, [1], [0.0])))      # [B, 11] of zeros
    nodes.append(helper.make_node("ScatterND", ["g_blank", "g_rows_col", "g_scores"], ["logits"], name="g_back_node"))
    return nodes, stored


def join_masked(models: list[onnx.ModelProto], cuts: np.ndarray) -> tuple[list, list]:
    """Every network answers every place. The answers of the wrong strips are multiplied by zero."""
    nodes, stored = [], []
    lows = [-3.0e38] + [float(c) for c in cuts]
    highs = [float(c) for c in cuts] + [3.0e38]
    stored.append(const("g_col0", np.array([0], dtype=np.int64)))
    nodes.append(helper.make_node("Gather", ["coords", "g_col0"], ["g_lon_col"], axis=1, name="g_lon_col_node"))    # [B, 1]
    parts = []
    for i, model in enumerate(models):
        score = copy_member(model, f"r{i}_", nodes, stored, "coords")
        stored += [const(f"g_lo{i}", np.array(lows[i], dtype=np.float32)), const(f"g_hi{i}", np.array(highs[i], dtype=np.float32))]
        nodes.append(helper.make_node("GreaterOrEqual", ["g_lon_col", f"g_lo{i}"], [f"g_ge{i}"], name=f"g_ge{i}_node"))
        nodes.append(helper.make_node("Less", ["g_lon_col", f"g_hi{i}"], [f"g_lt{i}"], name=f"g_lt{i}_node"))
        nodes.append(helper.make_node("And", [f"g_ge{i}", f"g_lt{i}"], [f"g_in{i}"], name=f"g_in{i}_node"))
        nodes.append(helper.make_node("Cast", [f"g_in{i}"], [f"g_m{i}"], to=TensorProto.FLOAT, name=f"g_m{i}_node"))
        nodes.append(helper.make_node("Mul", [score, f"g_m{i}"], [f"g_part{i}"], name=f"g_part{i}_node"))
        parts.append(f"g_part{i}")
    nodes.append(helper.make_node("Sum", parts, ["logits"], name="g_sum_node"))
    return nodes, stored


def join(models: list[onnx.ModelProto], cuts: np.ndarray, mode: str) -> onnx.ModelProto:
    opsets = [sorted((o.domain or "", int(o.version)) for o in m.opset_import) for m in models]
    if any(o != opsets[0] for o in opsets):
        sys.exit(f"the members use different operator sets, they cannot be joined: {opsets}")
    main = dict(opsets[0]).get("", 0)
    if not 16 <= main <= MAX_OPSET:
        sys.exit(f"the operator set of the members is {main}, this program needs 16 to {MAX_OPSET}")
    if len(cuts) != len(models) - 1 or not bool(np.all(np.diff(cuts) > 0)):
        sys.exit(f"{len(models)} members need {len(models) - 1} rising cuts, got {len(cuts)}")
    nodes, stored = (join_routed if mode == "routed" else join_masked)(models, cuts)
    graph = helper.make_graph(
        nodes, "one_network_per_strip",
        [helper.make_tensor_value_info("coords", TensorProto.FLOAT, ["batch", 2])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", NUM_CLASSES])],
        initializer=stored,
    )
    joined = helper.make_model(graph, opset_imports=[helper.make_opsetid(d, v) for d, v in opsets[0]], producer_name="regional_zip")
    joined.ir_version = min(MAX_IR, max(int(m.ir_version) for m in models))
    onnx.checker.check_model(joined)
    return joined


def session(raw: bytes, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])


def strip_of(lon: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """The strip of each longitude, by the same rule the joined model uses. float32 against float32."""
    return np.searchsorted(cuts.astype(np.float32), lon.astype(np.float32), side="right")


def load_training(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    names = set(table.schema.names)
    if "geometry" in names:
        geom = table["geometry"].combine_chunks()
        lon, lat = geom.field("x").to_numpy(), geom.field("y").to_numpy()
    else:
        lon, lat = table["lon"].to_numpy(), table["lat"].to_numpy()
    codes = table["worldcover"].to_numpy()
    idx = np.searchsorted(CLASS_CODES, codes)
    if np.any(idx >= NUM_CLASSES) or np.any(CLASS_CODES[np.minimum(idx, NUM_CLASSES - 1)] != codes):
        sys.exit("unknown class code in the training file")
    return np.column_stack((lon, lat)).astype(np.float32), idx.astype(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Join one network per strip of longitude into one hand-in zip.")
    parser.add_argument("--cuts", required=True, help="the strips_K.json file a strip training wrote")
    parser.add_argument("--members", required=True, help="pattern of the member zips with {k} for the strip number, for example out/reg{k:02d}of16.zip")
    parser.add_argument("--out", required=True, help="the zip to write")
    parser.add_argument("--mode", choices=("routed", "masked"), default="routed")
    parser.add_argument("--check", default="", help="the training parquet file. Every point is asked and the wrong labels are counted")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="for a test, check only the first N training points")
    args = parser.parse_args()

    info = json.loads(Path(args.cuts).read_text(encoding="utf-8"))
    cuts = np.asarray(info["cuts"], dtype=np.float32)
    n_strips = int(info["n_strips"])
    assert len(cuts) == n_strips - 1, (len(cuts), n_strips)
    paths = [Path(args.members.format(k=k)) for k in range(n_strips)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        sys.exit("these member files are missing: " + ", ".join(missing))
    out = Path(args.out)
    models = [read_member(p) for p in paths]
    joined = join(models, cuts, args.mode)
    raw = joined.SerializeToString()
    numbers = sum(int(np.prod(t.dims)) for t in joined.graph.initializer)
    print(f"joined {n_strips} strip networks, mode {args.mode}: {len(joined.graph.node)} building blocks, {numbers:,} stored numbers, "
          f"operator set {dict((o.domain or 'ai.onnx', o.version) for o in joined.opset_import)}, format {joined.ir_version}")

    # The joined model must give what the right member gives when it is asked alone.
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.uniform(-180, 180, 20_000), rng.uniform(-90, 90, 20_000)]).astype(np.float32)
    edge = []
    for c in cuts:                                         # right at every cut, and the float just below it
        edge += [[c, 10.0], [np.nextafter(np.float32(c), np.float32(-999.0)), 10.0]]
    x = np.concatenate([x, np.asarray(edge, dtype=np.float32), np.array([[-180, -90], [180, 90], [0, 0]], dtype=np.float32)])
    which = strip_of(x[:, 0], cuts)
    by_hand = np.zeros((len(x), NUM_CLASSES), dtype=np.float32)
    for k, model in enumerate(models):
        rows = np.flatnonzero(which == k)
        if len(rows):
            by_hand[rows] = session(model.SerializeToString(), args.threads).run(["logits"], {"coords": x[rows]})[0]
    sess = session(raw, args.threads)
    got = sess.run(["logits"], {"coords": x})[0]
    assert got.shape == (len(x), NUM_CLASSES) and got.dtype == np.float32, (got.shape, got.dtype)
    assert bool(np.isfinite(got).all()), "the joined model gives numbers that are not finite"
    gap = float(np.abs(got - by_hand).max())
    same = float((got.argmax(1) == by_hand.argmax(1)).mean())
    print(f"check against each member asked alone at {len(x):,} places: largest difference {gap:.2e}, same class at {100 * same:.3f} %")
    if gap > 1e-3 or same < 0.9999:
        sys.exit("the joined model does not match its members, nothing was written")
    one_strip = x[which == which[0]][:7]                   # a small batch where all other strips get no place at all
    small = sess.run(["logits"], {"coords": one_strip})[0]
    assert small.shape == (len(one_strip), NUM_CLASSES) and bool(np.isfinite(small).all()), "a batch from one strip only fails"
    single = sess.run(["logits"], {"coords": x[:1]})[0]
    assert np.allclose(single, got[:1], atol=1e-3), "a batch of one place gives other numbers"
    print("batches from one strip only and of one place: fine")

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("model.onnx", raw)
    tmp.replace(out)
    size_mb = out.stat().st_size / 1e6
    print(f"written {out} | {size_mb:.2f} MB")

    if args.check:
        coords, labels = load_training(Path(args.check))
        if args.limit:
            coords, labels = coords[:args.limit], labels[:args.limit]
        t0 = time.perf_counter()
        wrong = np.zeros(len(coords), dtype=bool)
        for a in range(0, len(coords), 65_536):
            pred = sess.run(["logits"], {"coords": coords[a:a + 65_536]})[0].argmax(1)
            wrong[a:a + 65_536] = pred != labels[a:a + 65_536]
        errors = int(wrong.sum())
        per_strip = np.bincount(strip_of(coords[:, 0], cuts)[wrong], minlength=n_strips)
        print(f"asked {len(coords):,} training points in {time.perf_counter() - t0:.0f} s on {args.threads} threads")
        print("wrong labels per strip: " + " ".join(f"{k}:{int(v)}" for k, v in enumerate(per_strip)))
        print(f"WRONG LABELS {errors:,} of {len(coords):,} | file {size_mb:.2f} MB | Overfitter score = {size_mb:.2f} + {errors:,} squared = {size_mb + float(errors) ** 2:,.2f}")


if __name__ == "__main__":
    main()
