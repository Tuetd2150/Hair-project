"""Merge the externally-stored ONNX weights into a single file for Android assets."""
from pathlib import Path

import onnx

PROJECT = Path(__file__).resolve().parents[1]
src = PROJECT / "export" / "hair3d.onnx"
dst = PROJECT / "export" / "hair3d_single.onnx"

m = onnx.load(str(src))  # loads external data next to the model
onnx.save_model(m, str(dst), save_as_external_data=False)
print(dst, dst.stat().st_size)
