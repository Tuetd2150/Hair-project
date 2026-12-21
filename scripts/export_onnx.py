"""Export HAIR 3D checkpoint to ONNX and verify with onnxruntime.

HAIR uses HyConv2d with grouped convolutions that depend on batch size, so the
export is fixed to batch=1 and a fixed spatial size.
"""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from hair_model import load_hair

PROJECT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--out", type=str, default=str(PROJECT / "export" / "hair3d.onnx"))
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_hair()
    x = torch.rand(1, 3, args.size, args.size)

    with torch.no_grad():
        torch.onnx.export(
            model,
            (x,),
            str(out_path),
            input_names=["input"],
            output_names=["output"],
            # opset 18 is required by torch>=2.6 dynamo exporter; forcing 17
            # triggers a version-converter failure onnx/onnxscript.
            opset_version=18,
            dynamo=True,
        )
    print("exported:", out_path, out_path.stat().st_size)

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    xn = x.numpy()
    y_ort = sess.run(None, {"input": xn})[0]
    with torch.no_grad():
        y_pt = model(x).numpy()
    print("ORT output shape:", y_ort.shape)
    print("max abs diff:", float(np.abs(y_ort - y_pt).max()))


if __name__ == "__main__":
    main()
