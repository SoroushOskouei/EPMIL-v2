"""Feature transforms fitted on training data: L2, patch- or slide-level z-scoring, PCA."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

_STATE_KEYS = ("standardize", "l2_normalize", "pca_dim", "pca_fit_patches", "seed", "patch_mean",
               "patch_std", "pca_mean", "pca_components", "slide_mean", "slide_std")


class FeatureTransform:
    def __init__(self, standardize="slide", l2_normalize=False, pca_dim: Optional[int] = None,
                 pca_fit_patches=50000, seed=0):
        self.standardize, self.l2_normalize = standardize, l2_normalize
        self.pca_dim, self.pca_fit_patches, self.seed = pca_dim, pca_fit_patches, seed
        self.patch_mean = self.patch_std = None
        self.pca_mean = self.pca_components = None
        self.slide_mean = self.slide_std = None

    @staticmethod
    def _to(t, ref):
        return t.to(device=ref.device, dtype=ref.dtype)

    def _pre(self, x):
        x = x.float()
        if self.l2_normalize:
            x = F.normalize(x, dim=-1)
        if self.patch_mean is not None:
            x = (x - self._to(self.patch_mean, x)) / self._to(self.patch_std, x)
        return x

    def fit_patch(self, bags) -> "FeatureTransform":
        if self.standardize == "patch":
            s = ss = None
            n = 0
            for b in bags:
                x = b.float()
                if self.l2_normalize:
                    x = F.normalize(x, dim=-1)
                x = x.double()
                s = x.sum(0) if s is None else s + x.sum(0)
                ss = (x * x).sum(0) if ss is None else ss + (x * x).sum(0)
                n += x.shape[0]
            mean = s / n
            self.patch_mean = mean.float()
            self.patch_std = (ss / n - mean * mean).clamp_min(0).sqrt().float().clamp_min(1e-6)
        if self.pca_dim:
            total = sum(b.shape[0] for b in bags)
            frac = min(1.0, self.pca_fit_patches / max(total, 1))
            g = torch.Generator().manual_seed(self.seed)
            parts = []
            for b in bags:
                k = max(1, int(round(b.shape[0] * frac)))
                parts.append(self._pre(b[torch.randperm(b.shape[0], generator=g)[:k]]))
            X = torch.cat(parts)
            self.pca_mean = X.mean(0)
            q = min(self.pca_dim, X.shape[0], X.shape[1])
            _, _, V = torch.pca_lowrank(X - self.pca_mean, q=q, center=False, niter=4)
            self.pca_components = V[:, :q].contiguous()
        return self

    def patch(self, x: torch.Tensor) -> torch.Tensor:
        """Patch-level transform, applied to bags before aggregation."""
        x = self._pre(x)
        if self.pca_components is not None:
            x = (x - self._to(self.pca_mean, x)) @ self._to(self.pca_components, x)
        return x

    def fit_slide(self, reps: torch.Tensor) -> None:
        flat = reps.reshape(-1, reps.shape[-1]).double()
        self.slide_mean = flat.mean(0).float().cpu()
        self.slide_std = flat.std(0, unbiased=False).float().clamp_min(1e-6).cpu()

    def slide(self, x: torch.Tensor, dims: Optional[int] = None) -> torch.Tensor:
        """Slide-level z-scoring after aggregation (identity if not fitted)."""
        if self.slide_mean is None:
            return x
        m, s = self.slide_mean, self.slide_std
        if dims is not None:
            m, s = m[:dims], s[:dims]
        return (x - self._to(m, x)) / self._to(s, x)

    def state_dict(self) -> dict:
        return {k: getattr(self, k) for k in _STATE_KEYS}

    @classmethod
    def from_state(cls, state: dict) -> "FeatureTransform":
        t = cls()
        for k in _STATE_KEYS:
            setattr(t, k, state.get(k))
        return t
