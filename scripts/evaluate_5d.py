"""Run HAIR 3D on a few test images of each of the 5 degradations and record metrics.

The official checkpoint only covers denoise/derain/dehaze (3D). Deblur and
low-light enhancement are run as out-of-distribution (OOD) experiments on the
same checkpoint and are labelled as such in the output.

Usage:
  python scripts/evaluate_5d.py                 # all available sets
  python scripts/evaluate_5d.py --tasks derain dehaze --n 2
  python scripts/evaluate_5d.py --onnx export/hair3d.onnx
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
TEST = PROJECT / "data" / "test"
OUT = PROJECT / "results"


def to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)[None]


def to_np(x: torch.Tensor) -> np.ndarray:
    return (x[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


TASKS = {
    # task: (input dir, target dir, synthetic sigma or None, in-domain?)
    "denoise": (None, TEST / "denoise" / "bsd68", 25, True),
    "derain": (TEST / "derain" / "Rain100L" / "input", TEST / "derain" / "Rain100L" / "target", None, True),
    "dehaze": (TEST / "dehaze" / "SOTS" / "input", TEST / "dehaze" / "SOTS" / "target", None, True),    "deblur": (TEST / "deblur" / "GoPro" / "input", TEST / "deblur" / "GoPro" / "target", None, False),
    "enhance": (TEST / "enhance" / "LOLv1" / "input", TEST / "enhance" / "LOLv1" / "target", None, False),
}


def make_noisy(clean: np.ndarray, sigma: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(clean.shape)
    return np.clip(clean + noise * sigma, 0, 255).astype(np.uint8)


def pad_input(x: torch.Tensor, mult: int = 8):
    """Pad to the next multiple of 8 with reflection (same as hair_model.pad_input)."""
    _, _, h, w = x.shape
    H = ((h + mult) // mult) * mult
    W = ((w + mult) // mult) * mult
    padh = H - h if h % mult != 0 else 0
    padw = W - w if w % mult != 0 else 0
    if padh or padw:
        x = F.pad(x, (0, padw, 0, padh), "reflect")
    return x, h, w


def match_input(inp_dir: Path, target: Path):
    """SOTS stores 10 hazy variants per GT (1400_1..1400_10 for 1400.png).

    The first variant (_1) is the standard outdoor-test pairing; prefer it
    explicitly instead of relying on lexicographic sort of all candidates.
    Other sets share target/input names.
    """
    if (inp_dir / target.name).exists():
        return inp_dir / target.name
    first = inp_dir / f"{target.stem}_1.png"
    if first.exists():
        return first
    cands = sorted(inp_dir.glob(target.stem + "_*"))
    return cands[0] if cands else None


def load_onnx_session(path):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def run_onnx(sess, x, tile=128, overlap=32):
    if x.shape[-1] <= tile and x.shape[-2] <= tile:
        xp, h, w = pad_input(x)
        y = sess.run(None, {"input": xp.numpy()})[0]
        return torch.clamp(torch.from_numpy(y), 0, 1)[:, :, :h, :w]
    # tiling through ONNX graph
    xp, h, w = pad_input(x)
    _, _, H, W = xp.shape
    stride = tile - overlap
    hs = list(range(0, H - tile, stride)) + [H - tile]
    ws = list(range(0, W - tile, stride)) + [W - tile]
    E = np.zeros((1, 3, H, W), np.float32)
    C = np.zeros_like(E)
    for hi in hs:
        for wi in ws:
            patch = xp[..., hi:hi + tile, wi:wi + tile]
            out = sess.run(None, {"input": patch.numpy()})[0]
            E[..., hi:hi + tile, wi:wi + tile] += out
            C[..., hi:hi + tile, wi:wi + tile] += 1
    y = np.clip(E / C, 0, 1)
    return torch.from_numpy(y)[:, :, :h, :w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--sigma", type=int, default=25)
    ap.add_argument("--onnx", type=str, default=None)
    ap.add_argument("--tile", type=int, default=128)
    args = ap.parse_args()

    sess = load_onnx_session(PROJECT / args.onnx) if args.onnx else None
    # ONNX-only evaluation must not require the PyTorch checkpoint or HAIR repo.
    if sess is not None:
        model = None
        restore = None
    else:
        from hair_model import load_hair, restore
        model = load_hair()

    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for task in args.tasks:
        inp_dir, tgt_dir, _, in_domain = TASKS[task]
        if tgt_dir is None or not tgt_dir.is_dir():
            continue
        targets = sorted([p for p in tgt_dir.iterdir() if p.suffix.lower() in (".png", ".jpg")])[: args.n]
        if not targets:
            print(f"[{task}] no target images, skipped")
            continue
        rows = []
        (OUT / task).mkdir(parents=True, exist_ok=True)
        for i, tp in enumerate(targets):
            clean = np.array(Image.open(tp).convert("RGB"))
            if inp_dir is None:
                degraded = make_noisy(clean, args.sigma, seed=i)
            else:
                ip = match_input(inp_dir, tp)
                if ip is None:
                    continue
                degraded = np.array(Image.open(ip).convert("RGB"))
                h = min(clean.shape[0], degraded.shape[0])
                w = min(clean.shape[1], degraded.shape[1])
                clean, degraded = clean[:h, :w], degraded[:h, :w]
            x = to_tensor(degraded)
            t0 = time.time()
            if sess is not None:
                y = run_onnx(sess, x, tile=args.tile)
            else:
                y = restore(model, x, tile=args.tile, overlap=32)
            dt = time.time() - t0
            restored = to_np(y)
            row = {
                "image": tp.name,
                "size": [int(clean.shape[1]), int(clean.shape[0])],
                "psnr_in": psnr(clean, degraded),
                "psnr_out": psnr(clean, restored),
                "ssim_in": ssim(clean, degraded),
                "ssim_out": ssim(clean, restored),
                "seconds": round(dt, 2),
            }
            rows.append(row)
            print(f"[{task}] {tp.name}: PSNR {row['psnr_in']:.2f} -> {row['psnr_out']:.2f} | "
                  f"SSIM {row['ssim_in']:.4f} -> {row['ssim_out']:.4f} | {dt:.1f}s")
            Image.fromarray(degraded).save(OUT / task / f"{tp.stem}_in.png")
            Image.fromarray(restored).save(OUT / task / f"{tp.stem}_out.png")
            if task not in ("denoise",):
                Image.fromarray(clean).save(OUT / task / f"{tp.stem}_gt.png")
        if rows:
            report[task] = {
                "in_domain": in_domain,
                "backend": "onnxruntime" if sess is not None else "pytorch",
                "n": len(rows),
                "psnr_in_mean": float(np.mean([r["psnr_in"] for r in rows])),
                "psnr_out_mean": float(np.mean([r["psnr_out"] for r in rows])),
                "ssim_in_mean": float(np.mean([r["ssim_in"] for r in rows])),
                "ssim_out_mean": float(np.mean([r["ssim_out"] for r in rows])),
                "rows": rows,
            }
    name = "eval_onnx.json" if sess is not None else "eval_pytorch.json"
    out_json = OUT / name
    if out_json.exists():
        old = json.loads(out_json.read_text(encoding="utf-8"))
        old.update(report)
        report = old
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", out_json)
    for t, r in report.items():
        print(f"{t:8s} in-domain={r['in_domain']}  PSNR {r['psnr_in_mean']:.2f} -> {r['psnr_out_mean']:.2f}  "
              f"SSIM {r['ssim_in_mean']:.4f} -> {r['ssim_out_mean']:.4f}")


if __name__ == "__main__":
    main()
