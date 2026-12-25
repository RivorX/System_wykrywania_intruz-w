"""Build optional static GPU batches from the matching local YOLO26 checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

import onnx
from onnx import helper, TensorProto

os.environ["YOLO_AUTOINSTALL"] = "false"


def optimize(path: Path, base: Path, target: Path) -> None:
    model = onnx.load(path)
    graph = model.graph
    shape = graph.input[0].type.tensor_type.shape.dim
    batch = shape[0].dim_value
    image = graph.input[0].name
    # The camera resizer supplies contiguous RGB bytes. Convert and normalize
    # inside the graph, reducing host upload traffic by a factor of four.
    graph.input[0].CopyFrom(helper.make_tensor_value_info(
        "rgb", TensorProto.UINT8, [batch, shape[2].dim_value, shape[3].dim_value, 3]))
    graph.initializer.append(helper.make_tensor("rgb_scale", TensorProto.FLOAT, [], [1 / 255]))
    nodes = [
        helper.make_node("Cast", ["rgb"], ["rgb_float"], to=TensorProto.FLOAT),
        helper.make_node("Transpose", ["rgb_float"], ["rgb_chw"], perm=[0, 3, 1, 2]),
        helper.make_node("Mul", ["rgb_chw", "rgb_scale"], [image]),
    ]
    for node in reversed(nodes):
        graph.node.insert(0, node)
    model.metadata_props.add(key="base_sha256", value=hashlib.sha256(base.read_bytes()).hexdigest())
    model.metadata_props.add(key="precision", value="fp32")
    onnx.checker.check_model(model)
    target.parent.mkdir(parents=True, exist_ok=True)
    share_weights(model, base, target)


def share_weights(model, base: Path, target: Path):
    """Reuse identical initializers by pointing into the base ONNX byte stream."""
    from onnx.external_data_helper import set_external_data

    data = base.read_bytes()
    for item in model.graph.initializer:
        raw = item.raw_data
        if len(raw) < 2048:
            continue
        offset = data.find(raw)
        if offset < 0:
            raise ValueError(f"{item.name} does not match the single-frame checkpoint")
        set_external_data(item, location=base.name, offset=offset, length=len(raw))
        item.ClearField("raw_data")
    target.write_bytes(model.SerializeToString())
    onnx.checker.check_model(str(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16), default=8)
    parser.add_argument("--compact", action="store_true", help="Export 512px single and batches 2, 4")
    args = parser.parse_args()
    for base in args.models:
        if base.suffix != ".onnx" or not base.is_file():
            parser.error("Pass the existing single-frame .onnx with its matching .pt alongside")
        if args.batch == 1 and not args.compact:
            # Insert the same RGB preprocessing used for batches directly into
            # the original graph. No re-export or training runtime required.
            optimize(base, base, base.with_suffix(".b1.fp32.onnx"))
            continue
        from ultralytics import YOLO
        with tempfile.TemporaryDirectory() as work:
            weights = Path(work) / base.with_suffix(".pt").name
            shutil.copyfile(base.with_suffix(".pt"), weights)
            if args.compact:
                target = base.with_name(base.stem + "-512.onnx")
                for count in (1, 2, 4):
                    result = YOLO(str(weights)).export(format="onnx", imgsz=512, batch=count,
                        dynamic=False, nms=False, simplify=False, device="cpu", opset=17)
                    if count == 1:
                        shutil.copyfile(result, target)
                    else:
                        optimize(Path(result), target, target.with_suffix(f".b{count}.fp32.onnx"))
                continue
            result = YOLO(str(weights)).export(format="onnx", imgsz=640, batch=args.batch,
                dynamic=False, nms=False, simplify=False, device="cpu", opset=17)
            optimize(Path(result), base, base.with_suffix(f".b{args.batch}.fp32.onnx"))


if __name__ == "__main__":
    main()
