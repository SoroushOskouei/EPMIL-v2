"""Bag (N, D) -> slide representation (K, D'): K = 1 for vectors, K > 1 for sets."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def kmeans(x: torch.Tensor, k: int, iters: int = 50, seed: int = 0) -> torch.Tensor:
    """k-means++ + Lloyd. Returns (k, D) centroids, largest cluster first."""
    n = x.shape[0]
    if n <= k:
        return x[torch.arange(k, device=x.device) % n].clone()
    g = torch.Generator().manual_seed(seed)
    first = int(torch.randint(n, (1,), generator=g))
    centers = [x[first]]
    d2 = ((x - x[first]) ** 2).sum(1)
    for _ in range(1, k):
        total = d2.sum()
        if total <= 0:
            i = int(torch.randint(n, (1,), generator=g))
        else:
            i = int(torch.multinomial((d2 / total).float().cpu(), 1, generator=g))
        centers.append(x[i])
        d2 = torch.minimum(d2, ((x - x[i]) ** 2).sum(1))
    c = torch.stack(centers)
    for _ in range(iters):
        assign = torch.cdist(x, c).argmin(1)
        counts = torch.bincount(assign, minlength=k)
        new = torch.zeros_like(c).index_add_(0, assign, x) / counts.clamp_min(1).unsqueeze(1).to(x.dtype)
        empty = counts == 0
        new[empty] = c[empty]
        shift = (new - c).abs().max()
        c = new
        if shift < 1e-6:
            break
    counts = torch.bincount(torch.cdist(x, c).argmin(1), minlength=k)
    return c[torch.argsort(counts, descending=True)]


class Aggregator(nn.Module):
    trainable = False
    set_size = 1

    def out_dim(self, d: int) -> int:
        return d

    def forward(self, bag: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class MeanPool(Aggregator):
    def forward(self, bag):
        return bag.mean(0, keepdim=True)


class MaxPool(Aggregator):
    def forward(self, bag):
        return bag.amax(0, keepdim=True)


class MinPool(Aggregator):
    def forward(self, bag):
        return bag.amin(0, keepdim=True)


class MedianPool(Aggregator):
    def forward(self, bag):
        return bag.median(0).values.unsqueeze(0)


class MeanMaxPool(Aggregator):
    def out_dim(self, d):
        return 2 * d

    def forward(self, bag):
        return torch.cat([bag.mean(0), bag.amax(0)]).unsqueeze(0)


class TopKMeanPool(Aggregator):
    """Per-dimension mean of the k largest values: a robust max."""

    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, bag):
        return bag.topk(min(self.k, bag.shape[0]), dim=0).values.mean(0, keepdim=True)


class LSEPool(Aggregator):
    """Log-sum-exp pooling: r -> 0 gives the mean, r -> inf gives the max."""

    def __init__(self, r: float):
        super().__init__()
        self.r = r

    def forward(self, bag):
        return ((torch.logsumexp(self.r * bag, 0) - math.log(bag.shape[0])) / self.r).unsqueeze(0)


class MomentPool(Aggregator):
    """Concatenated higher-order statistics of the patch distribution."""

    def __init__(self, names):
        super().__init__()
        self.names = list(names)

    def out_dim(self, d):
        return d * len(self.names)

    def forward(self, bag):
        mu = bag.mean(0)
        c = bag - mu
        std = ((c * c).mean(0) + 1e-8).sqrt()
        stats = {
            "mean": lambda: mu, "std": lambda: std,
            "skew": lambda: (c ** 3).mean(0) / std ** 3,
            "kurt": lambda: (c ** 4).mean(0) / std ** 4 - 3.0,
            "min": lambda: bag.amin(0), "max": lambda: bag.amax(0),
            "median": lambda: bag.median(0).values,
        }
        return torch.cat([stats[n]() for n in self.names]).unsqueeze(0)


class ClusterPool(Aggregator):
    """Future work: k-means sub-populations -> a set of K centroid vectors per slide."""

    def __init__(self, k: int, iters: int, seed: int):
        super().__init__()
        self.set_size, self.iters, self.seed = k, iters, seed

    def forward(self, bag):
        return kmeans(bag, self.set_size, self.iters, self.seed)


class AttentionPool(Aggregator):
    """Gated attention (Ilse et al.), H heads -> set of H vectors. Starts close to mean pooling."""

    trainable = True

    def __init__(self, dim, hidden=256, heads=1, gated=True, dropout=0.25):
        super().__init__()
        self.set_size = heads
        self.V = nn.Linear(dim, hidden)
        self.U = nn.Linear(dim, hidden) if gated else None
        self.drop = nn.Dropout(dropout)
        self.w = nn.Linear(hidden, heads)
        nn.init.normal_(self.w.weight, std=1e-3)
        nn.init.zeros_(self.w.bias)
        self.last_attention = None

    def forward_batch(self, x, mask):
        """x (B, N, D), mask (B, N) True = valid -> (B, H, D)."""
        h = torch.tanh(self.V(x))
        if self.U is not None:
            h = h * torch.sigmoid(self.U(x))
        s = self.w(self.drop(h)).masked_fill(~mask.unsqueeze(-1), float("-inf"))
        a = torch.softmax(s, dim=1)
        self.last_attention = a
        return torch.einsum("bnh,bnd->bhd", a, x)

    def forward(self, bag):
        mask = torch.ones(1, bag.shape[0], dtype=torch.bool, device=bag.device)
        return self.forward_batch(bag.unsqueeze(0), mask)[0]


def build_aggregator(cfg, dim: int) -> Aggregator:
    a = cfg.aggregation
    simple = {"mean": MeanPool, "max": MaxPool, "min": MinPool, "median": MedianPool, "meanmax": MeanMaxPool}
    if a in simple:
        return simple[a]()
    if a == "topk_mean":
        return TopKMeanPool(cfg.topk)
    if a == "lse":
        return LSEPool(cfg.lse_r)
    if a == "moments":
        return MomentPool(cfg.moment_list)
    if a == "cluster":
        return ClusterPool(cfg.n_clusters, cfg.kmeans_iters, cfg.seed)
    if a == "attention":
        return AttentionPool(dim, cfg.attn_hidden, cfg.attn_heads, cfg.attn_gated, cfg.attn_dropout)
    raise ValueError(f"Unknown aggregation {a}")
