"""Tile grid at an arbitrary MPP, filtered by the tissue fraction from the segmentation mask."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .segmentation import SegmentationResult


def grid_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile + 1, stride))
    if pos[-1] != length - tile:
        pos.append(length - tile)
    return pos


@dataclass
class TileGrid:
    canvas_xy: np.ndarray    # (N, 2) top-left at the feature MPP
    level0_xy: np.ndarray    # (N, 2) top-left in level-0 px
    tissue_frac: np.ndarray  # (N,)
    scale: float             # level-0 px per feature px
    tile_size: int
    mpp: float

    def __len__(self) -> int:
        return len(self.canvas_xy)


def make_tile_grid(seg: SegmentationResult, feature_mpp: float, tile_size: int, overlap: int = 0,
                   min_tissue_frac: float = 0.25, max_tiles: Optional[int] = None,
                   seed: int = 0) -> TileGrid:
    if not 0 <= overlap < tile_size:
        raise ValueError("tile_overlap must be in [0, tile_size)")
    W0, H0 = seg.dims
    scale = feature_mpp / seg.base_mpp
    Wf, Hf = int(math.ceil(W0 / scale)), int(math.ceil(H0 / scale))
    stride = tile_size - overlap
    gx, gy = np.meshgrid(np.asarray(grid_positions(Wf, tile_size, stride)),
                         np.asarray(grid_positions(Hf, tile_size, stride)))
    gx, gy = gx.ravel(), gy.ravel()

    mask = seg.mask.astype(np.uint8)
    Hm, Wm = mask.shape
    integral = cv2.integral(mask).astype(np.int64)          # (Hm+1, Wm+1)
    r = feature_mpp / seg.mpp                                # mask px per feature px
    x0 = np.clip(np.floor(gx * r).astype(np.int64), 0, Wm)
    x1 = np.clip(np.ceil((gx + tile_size) * r).astype(np.int64), 0, Wm)
    y0 = np.clip(np.floor(gy * r).astype(np.int64), 0, Hm)
    y1 = np.clip(np.ceil((gy + tile_size) * r).astype(np.int64), 0, Hm)
    tissue = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    frac = np.clip(tissue / max((tile_size * r) ** 2, 1.0), 0.0, 1.0)

    keep = np.flatnonzero(frac > min_tissue_frac)
    if max_tiles and len(keep) > max_tiles:
        keep = np.sort(np.random.default_rng(seed).choice(keep, max_tiles, replace=False))
    canvas = np.stack([gx[keep], gy[keep]], 1).astype(np.int64)
    level0 = np.round(canvas * scale).astype(np.int64)
    return TileGrid(canvas, level0, frac[keep].astype(np.float32), scale, tile_size, feature_mpp)
