from __future__ import annotations

import csv
import json
import os
import random
import zlib

import numpy as np
import torch


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, (np.ndarray, torch.Tensor)):
        return o.tolist()
    return str(o)


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def read_slide_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    for r in rows:
        if not r.get("slide_id"):
            if not r.get("path"):
                raise ValueError(f"{path}: every row needs 'slide_id' or 'path'")
            r["slide_id"] = os.path.splitext(os.path.basename(r["path"]))[0]
    return rows


def subsample_bag(features: torch.Tensor, max_patches, seed: int, key: str) -> torch.Tensor:
    """Deterministic random cap on the number of patches of one slide."""
    if not max_patches or features.shape[0] <= max_patches:
        return features
    g = torch.Generator().manual_seed(seed + zlib.crc32(key.encode()))
    idx = torch.randperm(features.shape[0], generator=g)[:max_patches].sort().values
    return features[idx]


def clone_state(module: torch.nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}
