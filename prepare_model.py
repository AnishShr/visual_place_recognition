"""Download the DINOv2 ONNX model and cut it at the layer AnyLoc uses.

The model is the pre-exported fp16 ONNX version of DINOv2 ViT-g/14 with registers
(onnx-community/dinov2-with-registers-giant), so no PyTorch export is needed. AnyLoc's descriptor is
the "value" projection of layer 31 (of 40), not the final output. This script keeps the graph from
the image input up to that tensor and drops the rest. The cut graph refers to the weights in the
original data file, so nothing is copied.

    python prepare_model.py      # ~2.3 GB download into data/models/, once
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import onnx
from onnx import TensorProto, helper

REPO = "onnx-community/dinov2-with-registers-giant"
REVISION = "5029fdc5ca9838f6df6ead077c822f32e4b01280"  # pinned: the files below are checked against it
FILES = {  # name -> (size in bytes, sha256), from the Hugging Face file listing at REVISION
    "model_fp16.onnx": (1007788, "ae684c5334e7a1d8b70396c0ff2d6e6ff6753d16521ef7cf9ede859fe6a08783"),
    "model_fp16.onnx_data": (2272970752, "d14241a819e6208b73339d403fd0811a53e9a8867b9f25b0b86ea6e4d0d0578f"),
}
LAYER = 31
CUT_TENSOR = f"/encoder/layer.{LAYER}/attention/attention/value/Add_output_0"
USER_AGENT = "vpr-takehome/0.1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, out: Path) -> None:
    size, digest = FILES[name]
    path = out / name
    if path.exists() and path.stat().st_size == size:
        print(f"{name}: present")
    else:
        part = path.with_suffix(path.suffix + ".part")
        start = part.stat().st_size if part.exists() else 0
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/onnx/{name}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if start else "wb") as f:
            if start and r.status != 206:  # server ignored the range: start over
                f.truncate(0)
                start = 0
            done, last = start, -1
            while chunk := r.read(1 << 22):
                f.write(chunk)
                done += len(chunk)
                pct = int(100 * done / size)
                if pct // 10 != last:
                    last = pct // 10
                    print(f"{name}: {done / 1e9:.2f} / {size / 1e9:.2f} GB", flush=True)
        part.rename(path)
    if path.stat().st_size != size or sha256(path) != digest:
        raise SystemExit(f"{name}: size or SHA-256 does not match the pinned revision; delete it and re-run")
    print(f"{name}: SHA-256 ok")


def cut(full: Path, out: Path) -> None:
    # Load the graph only: initializers stay references into model_fp16.onnx_data.
    model = onnx.load(full, load_external_data=False)
    names = {o for n in model.graph.node for o in n.output}
    if CUT_TENSOR not in names:
        raise SystemExit(f"{CUT_TENSOR} not found in the graph")
    # Shape inference gives the new output its type; it works on the graph alone (weights not loaded).
    model = onnx.shape_inference.infer_shapes(model)
    ex = onnx.utils.Extractor(model)
    infos = ex.value_infos if hasattr(ex, "value_infos") else ex.vimap  # renamed in onnx 1.17+
    if CUT_TENSOR not in infos:  # inference could not type it: declare it
        infos[CUT_TENSOR] = helper.make_tensor_value_info(CUT_TENSOR, TensorProto.FLOAT16,
                                                          ["batch", "tokens", 1536])
    inputs = [i.name for i in model.graph.input]
    sub = ex.extract_model(inputs, [CUT_TENSOR])
    onnx.save(sub, out)  # same folder as the data file, so its relative references resolve
    kept = sum(1 for n in sub.graph.node)
    print(f"cut at layer {LAYER} value: {kept} of {len(model.graph.node)} nodes -> {out}")


def describe(path: Path) -> dict:
    m = onnx.load(path, load_external_data=False)

    def io(v):
        t = v.type.tensor_type
        return {"name": v.name, "type": TensorProto.DataType.Name(t.elem_type),
                "shape": [d.dim_param or d.dim_value for d in t.shape.dim]}
    return {"inputs": [io(v) for v in m.graph.input], "outputs": [io(v) for v in m.graph.output]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/models/dinov2-with-registers-giant"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name, args.out)
    cut_path = args.out / f"layer{LAYER}_value_fp16.onnx"
    cut(args.out / "model_fp16.onnx", cut_path)
    info = {"repo": REPO, "revision": REVISION, "layer": LAYER, "tensor": CUT_TENSOR,
            "full": describe(args.out / "model_fp16.onnx"), "cut": describe(cut_path)}
    (args.out / "model_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
