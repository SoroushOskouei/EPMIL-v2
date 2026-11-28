"""Patch-level prototype heatmaps (paper Section 2.4.7) + QuPath GeoJSON."""
from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np
import torch

from .distances import pairwise_distance

_warned = False


def class_colors(n: int) -> list[tuple[int, int, int]]:
    import matplotlib
    cmap = matplotlib.colormaps["tab10"]
    cols = [(0, 90, 255), (230, 30, 30)]            # class 0 blue, class 1 red, as in the paper
    for i in range(max(n - 2, 0)):
        r, g, b, _ = cmap((i + 2) % 10)
        cols.append((int(255 * r), int(255 * g), int(255 * b)))
    return cols[:n]


@torch.no_grad()
def patch_class_distances(model, transform, features, device) -> torch.Tensor:
    """(N, C): distance of every patch to the nearest prototype vector of each class."""
    global _warned
    x = transform.patch(features.to(device))
    D = x.shape[1]
    protos = model.prototypes.detach()
    if protos.shape[-1] != D:
        if not _warned:
            print("Explain: representation is a concatenation (meanmax/moments); patches are compared "
                  "with the first block of each prototype (meaningful if it is mean/min/max/median).")
            _warned = True
        protos = protos[..., :D]
    x = transform.slide(x, dims=D)
    d = pairwise_distance(x, protos.reshape(-1, D), model.metric)
    return d.reshape(x.shape[0], protos.shape[0], -1).amin(-1)


def explain_slide(model, transform, data, wsi_path, classes, out_prefix, device,
                  thumb_max_side=2048, alpha_max=0.75) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import openslide
    from matplotlib.patches import Patch

    d = patch_class_distances(model, transform, data["features"], device).cpu()
    cls, dmin = d.argmin(1).numpy(), d.amin(1).numpy()
    prox = 1.0 - (dmin - dmin.min()) / (dmin.max() - dmin.min() + 1e-12)   # relative proximity

    slide = openslide.OpenSlide(wsi_path)
    W0, H0 = slide.dimensions
    thumb = np.asarray(slide.get_thumbnail((thumb_max_side, thumb_max_side)).convert("RGB"), np.float32)
    slide.close()
    th, tw = thumb.shape[:2]
    sx, sy = tw / W0, th / H0
    colors = np.asarray(class_colors(len(classes)), np.float32)
    color = np.zeros_like(thumb)
    alpha = np.zeros((th, tw), np.float32)
    t0 = float(data["tile_size_level0"])
    coords = data["coords"].numpy()
    for (x0, y0), c, p in zip(coords, cls, prox):
        xa, ya = int(x0 * sx), int(y0 * sy)
        xb, yb = max(xa + 1, int(math.ceil((x0 + t0) * sx))), max(ya + 1, int(math.ceil((y0 + t0) * sy)))
        color[ya:yb, xa:xb] = colors[c]
        alpha[ya:yb, xa:xb] = alpha_max * p
    a = alpha[..., None]
    overlay = (thumb * (1 - a) + color * a).clip(0, 255).astype(np.uint8)

    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    cv2.imwrite(f"{out_prefix}_heatmap.png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    ax[0].imshow(thumb.astype(np.uint8)); ax[0].set_title("Thumbnail")
    ax[1].imshow(overlay); ax[1].set_title("Nearest-prototype class (intensity = proximity)")
    for x in ax:
        x.axis("off")
    ax[1].legend(handles=[Patch(color=colors[i] / 255, label=c) for i, c in enumerate(classes)],
                 loc="lower right")
    plt.tight_layout()
    fig.savefig(f"{out_prefix}_explain.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    feats = []
    for (x0, y0), c, dm, p in zip(coords.tolist(), cls.tolist(), dmin.tolist(), prox.tolist()):
        ring = [[x0, y0], [x0 + t0, y0], [x0 + t0, y0 + t0], [x0, y0 + t0], [x0, y0]]
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                      "properties": {"objectType": "tile",
                                     "classification": {"name": classes[c],
                                                        "color": [int(v) for v in colors[c]]},
                                     "measurements": {"prototype_distance": dm, "relative_proximity": p}}})
    with open(f"{out_prefix}_tiles.geojson", "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
