from __future__ import annotations

import torch
import torch.nn.functional as F


def f1_score_batched(y_true: torch.Tensor, y_pred: torch.Tensor, n_classes: int,
                     average: str = "macro") -> torch.Tensor:
    """y_true (S,), y_pred (S,) or (P, S) -> scalar or (P,). Classes never seen nor predicted are ignored."""
    squeeze = y_pred.ndim == 1
    if squeeze:
        y_pred = y_pred.unsqueeze(0)
    pt = F.one_hot(y_pred, n_classes).float()
    tt = F.one_hot(y_true, n_classes).float().unsqueeze(0)
    tp = (pt * tt).sum(1)
    fp = (pt * (1 - tt)).sum(1)
    fn = ((1 - pt) * tt).sum(1)
    denom = 2 * tp + fp + fn
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp_min(1e-12), torch.zeros_like(denom))
    if average == "macro":
        present = (denom > 0).float()
        out = (f1 * present).sum(1) / present.sum(1).clamp_min(1)
    else:
        support = tt.sum(1)
        out = (f1 * support).sum(1) / support.sum(1).clamp_min(1)
    return out[0] if squeeze else out


def mean_margin(class_dist: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Normalised gap (closest wrong class - true class); class_dist (..., S, C) -> (...)."""
    idx = y.view(*([1] * (class_dist.ndim - 2)), -1, 1).expand(*class_dist.shape[:-1], 1)
    true = class_dist.gather(-1, idx).squeeze(-1)
    wrong = class_dist.scatter(-1, idx, float("inf")).amin(-1)
    return ((wrong - true) / (wrong.abs() + true.abs()).clamp_min(1e-12)).mean(-1)
