"""Tissue segmentation with the FusionUNet pipeline from infer.py (imported, not modified)."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import openslide
import torch
from torch.utils.data import DataLoader


def import_infer():
    try:
        import infer  # the attached infer.py
    except ImportError as exc:
        raise ImportError(
            "Could not import 'infer.py'. Put it in the project root next to the epmil/ folder "
            "or add its folder to PYTHONPATH."
        ) from exc
    return infer


@dataclass
class SegmentationResult:
    mask: np.ndarray     # bool (Ht, Wt) at `mpp`
    prob: np.ndarray     # float32 (Ht, Wt)
    mpp: float           # µm/px of mask
    base_mpp: float      # level-0 µm/px
    scale: float         # level-0 px per mask px
    dims: tuple          # level-0 (W0, H0)


class TissueSegmenter:
    """Same tiling / TTA / blending / post-processing as infer.py's main(), as a reusable callable."""

    def __init__(self, checkpoint, device, mpp=4.0, tile_size=None, overlap=100, batch_size=8,
                 num_workers=2, threshold=None, tta=True, min_tissue_area=20000.0,
                 min_hole_area=10000.0, base_mpp_override=None):
        self.seg = import_infer()
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Segmentation checkpoint not found: {checkpoint}")
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = self.seg.FusionUNet(**ckpt["model_kwargs"], pretrained=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.device = device
        self.model.to(device).eval()
        self.tile = int(tile_size or ckpt["img_size"])
        self.mean = np.asarray(ckpt["mean"], dtype=np.float32)
        self.std = np.asarray(ckpt["std"], dtype=np.float32)
        self.threshold = float(threshold if threshold is not None else ckpt.get("threshold", 0.5))
        self.mpp, self.overlap = float(mpp), int(overlap)
        self.batch_size, self.num_workers, self.tta = batch_size, num_workers, tta
        self.min_tissue_area, self.min_hole_area = min_tissue_area, min_hole_area
        self.base_mpp_override = base_mpp_override
        if not 0 <= self.overlap < self.tile // 2:
            raise ValueError(f"seg overlap must be in [0, {self.tile // 2})")

    @torch.no_grad()
    def __call__(self, wsi_path: str) -> SegmentationResult:
        seg = self.seg
        slide = openslide.OpenSlide(wsi_path)
        W0, H0 = slide.dimensions
        base_mpp = seg.get_base_mpp(slide, self.base_mpp_override)
        scale = self.mpp / base_mpp
        level = slide.get_best_level_for_downsample(max(scale, 1.0))
        ds = slide.level_downsamples[level]
        slide.close()

        Wt, Ht = int(math.ceil(W0 / scale)), int(math.ceil(H0 / scale))
        stride = self.tile - self.overlap
        coords = [(x, y) for y in seg.grid_positions(Ht, self.tile, stride)
                  for x in seg.grid_positions(Wt, self.tile, stride)]
        dataset = seg.WSITileDataset(wsi_path, coords, self.tile, scale, level, ds,
                                     self.mean, self.std, skip_bg=True)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False,
                            num_workers=self.num_workers, pin_memory=self.device.type == "cuda")

        weight = seg.blend_weight(self.tile, self.overlap)
        prob_sum = np.zeros((Ht, Wt), dtype=np.float32)
        w_sum = np.zeros((Ht, Wt), dtype=np.float32)
        use_amp = self.device.type == "cuda"
        for imgs, xs, ys, bg in loader:
            keep = ~bg.numpy().astype(bool)
            probs = np.zeros((imgs.size(0), self.tile, self.tile), dtype=np.float32)
            if keep.any():
                batch = imgs[torch.from_numpy(keep)].to(self.device, non_blocking=True)
                probs[keep] = seg.predict_batch(self.model, batch, self.device, use_amp,
                                                tta=self.tta).cpu().numpy()
            for p, tx, ty in zip(probs, xs.tolist(), ys.tolist()):
                h, w = min(self.tile, Ht - ty), min(self.tile, Wt - tx)
                prob_sum[ty:ty + h, tx:tx + w] += p[:h, :w] * weight[:h, :w]
                w_sum[ty:ty + h, tx:tx + w] += weight[:h, :w]

        prob = prob_sum / np.maximum(w_sum, 1e-6)
        mask = seg.postprocess(prob, self.threshold, self.mpp, self.min_tissue_area, self.min_hole_area)
        return SegmentationResult(mask=mask, prob=prob, mpp=self.mpp, base_mpp=base_mpp,
                                  scale=scale, dims=(W0, H0))
