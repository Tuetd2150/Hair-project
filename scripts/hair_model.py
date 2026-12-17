"""Shared helpers for loading HAIR and running tiled inference."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
HAIR_REPO = PROJECT / "repos" / "HAIR"
CKPT = HAIR_REPO / "ckpt" / "hair3d.ckpt"

sys.path.insert(0, str(HAIR_REPO))

from net.HAIR import HAIR  # noqa: E402


def load_hair(ckpt: Path = CKPT) -> HAIR:
    state = torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]
    if all(k.startswith("net.") for k in state):
        state = {k[len("net."):]: v for k, v in state.items()}
    model = HAIR()
    model.load_state_dict(state, strict=True)
    return model.eval()


def pad_input(x: torch.Tensor, mult: int = 8):
    _, _, h, w = x.shape
    H = ((h + mult) // mult) * mult
    W = ((w + mult) // mult) * mult
    padh = H - h if h % mult != 0 else 0
    padw = W - w if w % mult != 0 else 0
    if padh or padw:
        x = F.pad(x, (0, padw, 0, padh), "reflect")
    return x, h, w


@torch.no_grad()
def tile_eval(model, x: torch.Tensor, tile: int = 128, overlap: int = 32) -> torch.Tensor:
    b, c, h, w = x.shape
    tile = min(tile, h, w)
    stride = tile - overlap
    h_idx = list(range(0, h - tile, stride)) + [h - tile]
    w_idx = list(range(0, w - tile, stride)) + [w - tile]
    E = torch.zeros(b, c, h, w)
    W = torch.zeros_like(E)
    for hi in h_idx:
        for wi in w_idx:
            patch = x[..., hi:hi + tile, wi:wi + tile]
            out = model(patch)
            E[..., hi:hi + tile, wi:wi + tile] += out
            W[..., hi:hi + tile, wi:wi + tile] += 1
    return torch.clamp(E / W, 0, 1)


@torch.no_grad()
def restore(model, x: torch.Tensor, tile: int = 128, overlap: int = 32) -> torch.Tensor:
    x, h, w = pad_input(x)
    if min(h, w) > tile:
        y = tile_eval(model, x, tile, overlap)
    else:
        y = model(x)
    return torch.clamp(y, 0, 1)[:, :, :h, :w]
