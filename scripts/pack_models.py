"""Share identical 512/640 weights inside a staged PyInstaller model directory."""
from pathlib import Path
import hashlib
import shutil
import sys

import onnx
from onnx.external_data_helper import set_external_data


def compact_pair(source: Path, target: Path, stem: str):
    base = source / f"{stem}.onnx"
    small = source / f"{stem}-512.onnx"
    data = base.read_bytes()
    shutil.copyfile(base, target / base.name)
    original_digest = hashlib.sha256(small.read_bytes()).hexdigest()
    for batch in (1, 2, 4):
        path = small if batch == 1 else small.with_suffix(f".b{batch}.fp32.onnx")
        if not path.exists():
            continue
        model = onnx.load(path)
        if batch != 1:
            meta = {item.key: item for item in model.metadata_props}
            if meta["base_sha256"].value != original_digest:
                raise ValueError(f"Stale batch graph: {path}")
            meta["base_sha256"].value = compact_digest
        for item in model.graph.initializer:
            if len(item.raw_data) < 2048:
                continue
            offset = data.find(item.raw_data)
            if offset >= 0:
                set_external_data(item, location=base.name, offset=offset, length=len(item.raw_data))
                item.ClearField("raw_data")
        packed = target / path.name
        packed.write_bytes(model.SerializeToString())
        onnx.checker.check_model(str(packed))
        if batch == 1:
            compact_digest = hashlib.sha256(packed.read_bytes()).hexdigest()
        # Check the resolved weights, including tensors unique to the smaller grid.
        original = onnx.load(path)
        restored = onnx.load(packed)
        for graph in (original.graph, restored.graph):
            for tensor in graph.initializer:
                tensor.ClearField("data_location")
        if original.graph != restored.graph:
            raise ValueError(f"Model graph or weights changed: {path}")
        print(f"{path.name}: {packed.stat().st_size:,} bytes")


if __name__ == "__main__":
    source = Path(__file__).resolve().parents[1] / "models/base"
    target = Path(sys.argv[1]).resolve()
    if target == source.resolve():
        raise SystemExit("Use a separate staging directory")
    target.mkdir(parents=True, exist_ok=True)
    for stem in ("yolo26n", "yolo26n-seg"):
        compact_pair(source, target, stem)
