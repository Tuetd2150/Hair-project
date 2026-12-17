import json
from pathlib import Path
src = json.loads(Path('results/eval_onnx.json').read_text(encoding='utf-8'))
dst_path = Path('results/eval_pytorch.json')
dst = json.loads(dst_path.read_text(encoding='utf-8'))
for k, v in src.items():
    dst[k] = v
dst_path.write_text(json.dumps(dst, indent=2, ensure_ascii=False), encoding='utf-8')
print(list(dst))
