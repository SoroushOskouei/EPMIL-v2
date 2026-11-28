"""Point and set distances between slide representations and prototypes."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def pairwise_distance(a: torch.Tensor, b: torch.Tensor, metric: str = "euclidean") -> torch.Tensor:
    """a (n, D), b (m, D) -> (n, m)."""
    if metric in ("euclidean", "sqeuclidean"):
        sq = (a * a).sum(-1, keepdim=True) + (b * b).sum(-1).unsqueeze(0) - 2.0 * (a @ b.transpose(0, 1))
        sq = sq.clamp_min(0.0)
        return sq if metric == "sqeuclidean" else torch.sqrt(sq + 1e-12)
    if metric == "cosine":
        return 1.0 - F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(0, 1)
    if metric == "manhattan":
        return torch.cdist(a, b, p=1.0)
    raise ValueError(f"Unknown metric {metric}")


def set_distance(reps: torch.Tensor, protos: torch.Tensor, metric: str, mode: str) -> torch.Tensor:
    """reps (S, K, D), protos (C, M, Kp, D) -> (S, C, M).

    With K = Kp = 1 every mode reduces to the plain point distance (the paper's setting).
    """
    S, K, D = reps.shape
    C, M, Kp, _ = protos.shape
    d = pairwise_distance(reps.reshape(S * K, D), protos.reshape(C * M * Kp, D), metric)
    d = d.reshape(S, K, C, M, Kp)
    if K == 1 and Kp == 1:
        return d[:, 0, :, :, 0]
    a2b = d.amin(dim=4)          # (S, K, C, M): slide vector -> nearest prototype vector
    b2a = d.amin(dim=1)          # (S, C, M, Kp): prototype vector -> nearest slide vector
    if mode == "chamfer":
        return 0.5 * (a2b.mean(1) + b2a.mean(-1))
    if mode == "one_sided_chamfer":
        return a2b.mean(1)
    if mode == "hausdorff":
        return torch.maximum(a2b.amax(1), b2a.amax(-1))
    if mode == "avg_hausdorff":
        return torch.maximum(a2b.mean(1), b2a.mean(-1))
    raise ValueError(f"Unknown set distance {mode}")
