"""EP-MIL prototype classifier and checkpoint helpers."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .aggregation import Aggregator, build_aggregator
from .distances import set_distance
from .transforms import FeatureTransform


class EPMIL(nn.Module):
    """C classes x M prototypes; each prototype is a set of Kp vectors (Kp = 1 in the paper)."""

    def __init__(self, n_classes, n_prototypes, set_size, dim, aggregator: Aggregator,
                 metric="euclidean", set_distance="chamfer", class_reduction="min",
                 softmin_tau=1.0, temperature=1.0, learn_temperature=True):
        super().__init__()
        self.aggregator = aggregator
        self.n_classes, self.n_prototypes, self.set_size, self.dim = n_classes, n_prototypes, set_size, dim
        self.metric, self.set_mode = metric, set_distance
        self.class_reduction, self.softmin_tau = class_reduction, softmin_tau
        self.prototypes = nn.Parameter(torch.zeros(n_classes, n_prototypes, set_size, dim))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(temperature)),
                                            requires_grad=learn_temperature)

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def _reduce(self, d):
        if self.class_reduction == "min":
            return d.amin(-1)
        return -self.softmin_tau * torch.logsumexp(-d / self.softmin_tau, dim=-1)

    def class_distances(self, reps, prototypes=None):
        """reps (S, K, D) -> (S, C)."""
        p = self.prototypes if prototypes is None else prototypes
        return self._reduce(set_distance(reps, p, self.metric, self.set_mode))

    def logits(self, reps):
        return -self.class_distances(reps) / self.temperature

    def population_class_distances(self, reps, population):
        """population (P, C, M, Kp, D) -> (P, S, C), evaluated in one pass."""
        P, C, M, K, D = population.shape
        d = set_distance(reps, population.reshape(P * C, M, K, D), self.metric, self.set_mode)
        return self._reduce(d).reshape(reps.shape[0], P, C).permute(1, 0, 2)


def build_model(cfg, n_classes: int, aggregator: Aggregator, dim: int) -> EPMIL:
    return EPMIL(n_classes, cfg.n_prototypes, aggregator.set_size, aggregator.out_dim(dim), aggregator,
                 cfg.metric, cfg.set_distance, cfg.class_reduction, cfg.softmin_tau,
                 cfg.temperature or 1.0, cfg.learn_temperature)


@torch.no_grad()
def represent(bag: torch.Tensor, transform: FeatureTransform, aggregator: Aggregator, device) -> torch.Tensor:
    """Raw bag (N, D_raw) -> slide representation (K, D')."""
    aggregator.eval()
    x = transform.patch(bag.to(device))
    return transform.slide(aggregator(x))


def load_checkpoint(path: str, device):
    from .config import TrainConfig
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**ck["config"])
    transform = FeatureTransform.from_state(ck["transform"])
    model = build_model(cfg, len(ck["classes"]), build_aggregator(cfg, ck["dim"]), ck["dim"])
    model.load_state_dict(ck["model_state"])
    model.to(device).eval()
    return model, transform, cfg, ck
