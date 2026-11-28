"""Tissue segmentation (infer.py) -> tiles at the chosen MPP -> foundation-model features."""
from __future__ import annotations

import os
from dataclasses import asdict

import cv2
import numpy as np
import openslide
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import PreprocessConfig
from .extractors import FeatureExtractor, build_extractor
from .segmentation import TissueSegmenter, import_infer
from .tiling import make_tile_grid
from .utils import read_slide_csv, resolve_device, save_json, set_seed


def make_segmenter(cfg: PreprocessConfig, device) -> TissueSegmenter:
    return TissueSegmenter(cfg.seg_checkpoint, device, mpp=cfg.seg_mpp, tile_size=cfg.seg_tile_size,
                           overlap=cfg.seg_overlap, batch_size=cfg.seg_batch_size,
                           num_workers=cfg.num_workers, threshold=cfg.seg_threshold, tta=cfg.seg_tta,
                           min_tissue_area=cfg.seg_min_tissue_area, min_hole_area=cfg.seg_min_hole_area,
                           base_mpp_override=cfg.base_mpp_override)


def preprocess_slide(slide_id: str, wsi_path: str, cfg: PreprocessConfig, segmenter: TissueSegmenter,
                     extractor: FeatureExtractor, device, features_path: str, mask_dir=None) -> bool:
    seg = import_infer()
    result = segmenter(wsi_path)
    if mask_dir:
        os.makedirs(mask_dir, exist_ok=True)
        cv2.imwrite(os.path.join(mask_dir, f"{slide_id}_mask.png"), result.mask.astype(np.uint8) * 255)

    feature_mpp = cfg.resolved_feature_mpp
    grid = make_tile_grid(result, feature_mpp, cfg.tile_size, cfg.tile_overlap, cfg.min_tissue_frac,
                          cfg.max_tiles_per_slide, cfg.seed)
    if len(grid) == 0:
        print(f"[{slide_id}] no tile above {cfg.min_tissue_frac:.0%} tissue - skipped.")
        return False

    slide = openslide.OpenSlide(wsi_path)
    level = slide.get_best_level_for_downsample(max(grid.scale, 1.0))
    ds = slide.level_downsamples[level]
    slide.close()

    dataset = seg.WSITileDataset(wsi_path, [(int(x), int(y)) for x, y in grid.canvas_xy], cfg.tile_size,
                                 grid.scale, level, ds, np.asarray(extractor.mean, np.float32),
                                 np.asarray(extractor.std, np.float32), skip_bg=False)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                        pin_memory=device.type == "cuda")
    use_amp = cfg.amp and device.type == "cuda"
    feats = []
    for imgs, *_ in tqdm(loader, desc=f"{slide_id}", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            emb = extractor(imgs)
        feats.append(emb.float().cpu())

    meta = {
        "slide_id": slide_id, "wsi_path": os.path.abspath(wsi_path), "base_mpp": result.base_mpp,
        "feature_mpp": feature_mpp, "magnification_equiv": 10.0 / feature_mpp,
        "tile_size": cfg.tile_size, "tile_size_level0": cfg.tile_size * grid.scale,
        "extractor": extractor.name, "dim": extractor.dim, "input_size": extractor.input_size,
        "token_pooling": extractor.token_pooling, "seg_mpp": result.mpp, "n_tiles": len(grid),
        "preprocess": asdict(cfg),
    }
    os.makedirs(os.path.dirname(os.path.abspath(features_path)), exist_ok=True)
    torch.save({"features": torch.cat(feats).half(),
                "coords": torch.from_numpy(grid.level0_xy),
                "tissue_frac": torch.from_numpy(grid.tissue_frac),
                "tile_size_level0": float(cfg.tile_size * grid.scale),
                "meta": meta}, features_path)
    return True


def run_preprocess(cfg: PreprocessConfig) -> None:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    rows = read_slide_csv(cfg.csv)
    feat_dir, mask_dir = os.path.join(cfg.out_dir, "features"), os.path.join(cfg.out_dir, "masks")
    os.makedirs(feat_dir, exist_ok=True)
    save_json(asdict(cfg), os.path.join(cfg.out_dir, "preprocess_config.json"))

    todo = [r for r in rows if cfg.overwrite or not os.path.exists(os.path.join(feat_dir, f"{r['slide_id']}.pt"))]
    mpp = cfg.resolved_feature_mpp
    print(f"{len(rows)} slides, {len(todo)} to process | features at {mpp:.3f} µm/px (≈×{10 / mpp:g}), "
          f"tile {cfg.tile_size}px, extractor {cfg.extractor}, device {device}")
    if not todo:
        return
    segmenter = make_segmenter(cfg, device)
    extractor = build_extractor(cfg.extractor, device, cfg.input_size, cfg.token_pooling)
    print(f"Extractor dim {extractor.dim}, input {extractor.input_size}px, pooling {extractor.token_pooling}")

    failed = []
    for r in tqdm(todo, desc="Slides"):
        try:
            preprocess_slide(r["slide_id"], r["path"], cfg, segmenter, extractor, device,
                             os.path.join(feat_dir, f"{r['slide_id']}.pt"), mask_dir)
        except Exception as exc:  # keep going; report at the end
            print(f"[{r['slide_id']}] FAILED: {exc}")
            failed.append({"slide_id": r["slide_id"], "error": str(exc)})
    if failed:
        save_json(failed, os.path.join(cfg.out_dir, "failed_slides.json"))
        print(f"{len(failed)} slides failed - see failed_slides.json")
