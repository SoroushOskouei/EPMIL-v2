"""Slide classification with a trained EP-MIL checkpoint (features extracted on the fly if missing)."""
from __future__ import annotations

import csv
import os
from dataclasses import fields

import numpy as np
import torch
from tqdm.auto import tqdm

from .config import PredictConfig, PreprocessConfig
from .model import load_checkpoint, represent
from .utils import read_slide_csv, resolve_device, save_json, subsample_bag


class _OnTheFlyPreprocessor:
    def __init__(self, preprocess_meta: dict, cfg: PredictConfig, device):
        from .extractors import build_extractor
        from .preprocess import make_segmenter
        names = {f.name for f in fields(PreprocessConfig)}
        values = {k: v for k, v in preprocess_meta.items() if k in names}
        values.update(seg_checkpoint=cfg.seg_checkpoint or values.get("seg_checkpoint"), device=cfg.device,
                      batch_size=cfg.batch_size, num_workers=cfg.num_workers, overwrite=False)
        self.cfg, self.device = PreprocessConfig(**values), device
        self.segmenter = make_segmenter(self.cfg, device)
        self.extractor = build_extractor(self.cfg.extractor, device, self.cfg.input_size, self.cfg.token_pooling)
        self.mask_dir = os.path.join(cfg.out_dir, "masks")

    def __call__(self, slide_id, wsi_path, features_path) -> bool:
        from .preprocess import preprocess_slide
        return preprocess_slide(slide_id, wsi_path, self.cfg, self.segmenter, self.extractor,
                                self.device, features_path, self.mask_dir)


def _metrics(results, classes):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                                 roc_auc_score)
    lab = [r for r in results if r["label"] in classes]
    if not lab:
        return None
    C = len(classes)
    yt = [classes.index(r["label"]) for r in lab]
    yp = [classes.index(r["pred"]) for r in lab]
    present = sorted(set(yt) | set(yp))
    out = {
        "n": len(lab),
        "f1_macro": float(f1_score(yt, yp, average="macro", labels=present, zero_division=0)),
        "f1_weighted": float(f1_score(yt, yp, average="weighted", labels=present, zero_division=0)),
        "f1_per_class": dict(zip(classes, f1_score(yt, yp, average=None, labels=list(range(C)),
                                                   zero_division=0).tolist())),
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "confusion_matrix": confusion_matrix(yt, yp, labels=list(range(C))).tolist(),
    }
    probs = np.array([[r[f"prob_{c}"] for c in classes] for r in lab])
    try:
        out["auc"] = float(roc_auc_score(yt, probs[:, 1]) if C == 2 else
                           roc_auc_score(yt, probs, multi_class="ovr", labels=list(range(C))))
    except ValueError:
        pass
    return out


def predict(cfg: PredictConfig) -> None:
    device = resolve_device(cfg.device)
    model, transform, tcfg, ck = load_checkpoint(cfg.checkpoint, device)
    classes = ck["classes"]
    if cfg.csv:
        rows = read_slide_csv(cfg.csv)
        if cfg.split:
            rows = [r for r in rows if r.get("split", "").lower() == cfg.split.lower()]
    elif cfg.wsi:
        rows = [{"slide_id": os.path.splitext(os.path.basename(cfg.wsi))[0], "path": cfg.wsi}]
    else:
        raise ValueError("Pass --csv or --wsi")
    os.makedirs(cfg.out_dir, exist_ok=True)

    pre, results = None, []
    for r in tqdm(rows, desc="Predicting"):
        sid = r["slide_id"]
        fpath = os.path.join(cfg.features_dir, f"{sid}.pt")
        if not os.path.exists(fpath):
            if not r.get("path"):
                print(f"[{sid}] no features and no WSI path - skipped")
                continue
            if pre is None:
                pre = _OnTheFlyPreprocessor(ck["feature_meta"]["preprocess"], cfg, device)
            if not pre(sid, r["path"], fpath):
                continue
        data = torch.load(fpath, map_location="cpu", weights_only=False)
        if data["features"].shape[0] == 0:
            continue
        bag = subsample_bag(data["features"], cfg.max_patches, tcfg.seed, sid)
        with torch.no_grad():
            rep = represent(bag, transform, model.aggregator, device)
            cd = model.class_distances(rep.unsqueeze(0))[0]
            prob = torch.softmax(-cd / model.temperature, 0)
        out = {"slide_id": sid, "label": r.get("label", ""), "pred": classes[int(cd.argmin())],
               "n_patches": int(bag.shape[0])}
        for i, c in enumerate(classes):
            out[f"prob_{c}"] = float(prob[i])
            out[f"dist_{c}"] = float(cd[i])
        results.append(out)
        if cfg.explain:
            from .explain import explain_slide
            explain_slide(model, transform, data, r.get("path") or data["meta"]["wsi_path"], classes,
                          os.path.join(cfg.out_dir, "heatmaps", sid), device,
                          cfg.thumb_max_side, cfg.alpha_max)

    if not results:
        print("No slides were predicted.")
        return
    csv_path = os.path.join(cfg.out_dir, "predictions.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    metrics = _metrics(results, classes)
    if metrics:
        save_json(metrics, os.path.join(cfg.out_dir, "metrics.json"))
        print(f"F1 macro {metrics['f1_macro']:.4f} | F1 weighted {metrics['f1_weighted']:.4f} | "
              f"n {metrics['n']}")
    print(f"Predictions: {csv_path}")
