"""Merge PyTorch and ONNX evaluation reports into one read-only comparison file.

The two backend reports must stay separate: overwriting results/eval_pytorch.json
with ONNX numbers made the PyTorch table inaccurate. This script writes a new
file instead and records the backend for each task.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PT = ROOT / "results" / "eval_pytorch.json"
ORT = ROOT / "results" / "eval_onnx.json"
OUT = ROOT / "results" / "eval_merged.json"

merged = {}
for path, backend in ((PT, "pytorch"), (ORT, "onnxruntime")):
    if not path.exists():
        continue
    for task, row in json.loads(path.read_text(encoding="utf-8")).items():
        merged[f"{task}:{backend}"] = {"backend": backend, **row}

OUT.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"wrote {OUT} ({len(merged)} entries)")
