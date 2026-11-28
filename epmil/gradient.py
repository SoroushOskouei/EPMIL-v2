"""Gradient-based (and hybrid) training of prototypes and of the attention aggregator."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .metrics import f1_score_batched
from .utils import clone_state


@dataclass
class SlideData:
    y: torch.Tensor                    # (S,) long, CPU
    reps: Optional[torch.Tensor] = None  # (S, K, D) for fixed aggregators
    bags: Optional[list] = None        # list of (N_i, D) for trainable aggregators

    def __len__(self):
        return int(self.y.shape[0])


def pad_bags(bags, device):
    n, d = max(b.shape[0] for b in bags), bags[0].shape[1]
    x = torch.zeros(len(bags), n, d, device=device)
    mask = torch.zeros(len(bags), n, dtype=torch.bool, device=device)
    for i, b in enumerate(bags):
        x[i, : b.shape[0]] = b.to(device).float()
        mask[i, : b.shape[0]] = True
    return x, mask


def attention_entropy(a, mask):
    ent = -(a * torch.log(a.clamp_min(1e-12))).sum(1)                  # (B, H)
    return (ent / torch.log(mask.sum(1, keepdim=True).float().clamp_min(2))).mean()


def prototype_redundancy(protos):
    p = F.normalize(protos.mean(2), dim=-1)                           # (C, M, D)
    M = p.shape[1]
    if M < 2:
        return protos.new_zeros(())
    sim = p @ p.transpose(1, 2)
    off = ~torch.eye(M, dtype=torch.bool, device=p.device)
    return sim[:, off].clamp_min(0).pow(2).mean()


def calibrate_temperature(model, dist, y) -> float:
    """Fit the softmax temperature on held-out distances (NLL). Predictions are unchanged."""
    d, y = dist.detach(), y.to(dist.device)
    log_t = torch.tensor(math.log(max(float(d.std()), 1e-3)), device=d.device, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(-d / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    value = float(log_t.detach().clamp(-7.0, 7.0))
    if not math.isfinite(value):
        return float(model.temperature)
    model.log_temperature.data.fill_(value)
    return math.exp(value)


class GradientOptimizer:
    def __init__(self, model, cfg, device, log=print):
        self.model, self.cfg, self.device, self.log = model, cfg, device, log
        self.gen = torch.Generator().manual_seed(cfg.seed)
        self.average = "macro" if cfg.fitness_metric == "f1_macro" else "weighted"

    def _encode(self, data: SlideData, idx, training: bool):
        agg = self.model.aggregator
        if not agg.trainable:
            return data.reps[idx].to(self.device), None
        bags = [data.bags[i] for i in idx]
        if training and self.cfg.patch_dropout > 0:
            bags = [b[torch.randperm(b.shape[0], generator=self.gen)
                      [: max(1, int(round(b.shape[0] * (1 - self.cfg.patch_dropout))))]] for b in bags]
        x, mask = pad_bags(bags, self.device)
        return agg.forward_batch(x, mask), mask

    @torch.no_grad()
    def evaluate(self, data: SlideData) -> dict:
        m = self.model
        m.eval()
        dists = []
        for s in range(0, len(data), self.cfg.batch_size):
            reps, _ = self._encode(data, list(range(s, min(s + self.cfg.batch_size, len(data)))), False)
            dists.append(m.class_distances(reps))
        dist = torch.cat(dists)
        y = data.y.to(self.device)
        pred = dist.argmin(1)
        f1m = float(f1_score_batched(y, pred, m.n_classes, "macro"))
        f1w = float(f1_score_batched(y, pred, m.n_classes, "weighted"))
        return {"f1": f1m if self.average == "macro" else f1w, "f1_macro": f1m, "f1_weighted": f1w,
                "loss": float(F.cross_entropy(-dist / m.temperature, y)), "pred": pred.cpu(), "dist": dist}

    @torch.no_grad()
    def _auto_temperature(self, data):
        t = max(float(self.evaluate(data)["dist"].std()), 1e-3)
        self.model.log_temperature.data.fill_(math.log(t))

    def _optimizer(self):
        cfg, m = self.cfg, self.model
        agg = [p for n, p in m.named_parameters() if p.requires_grad and n.startswith("aggregator.")]
        rest = [p for n, p in m.named_parameters() if p.requires_grad and not n.startswith("aggregator.")]
        groups = [{"params": rest, "weight_decay": 0.0}]
        if agg:
            groups.append({"params": agg, "weight_decay": cfg.weight_decay})
        if cfg.optim == "sgd":
            return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum)
        return (torch.optim.AdamW if cfg.optim == "adamw" else torch.optim.Adam)(groups, lr=cfg.lr)

    def fit(self, train_data: SlideData, val_data: Optional[SlideData] = None):
        cfg, m = self.cfg, self.model
        if cfg.temperature is None:
            self._auto_temperature(train_data)
        opt = self._optimizer()
        sched = None
        if cfg.scheduler == "cosine":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
        elif cfg.scheduler == "plateau":
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=10)
        weight = None
        if cfg.class_weighting:
            counts = torch.bincount(train_data.y, minlength=m.n_classes).float()
            weight = (counts.sum() / (m.n_classes * counts.clamp_min(1))).to(self.device)

        monitor = val_data if val_data is not None else train_data
        best_key, best_state, best_epoch, stale, history = None, clone_state(m), 0, 0, []
        log_every = max(1, cfg.epochs // 20)
        for epoch in range(1, cfg.epochs + 1):
            m.train()
            perm = torch.randperm(len(train_data), generator=self.gen).tolist()
            total = 0.0
            for s in range(0, len(perm), cfg.batch_size):
                idx = perm[s: s + cfg.batch_size]
                reps, mask = self._encode(train_data, idx, True)
                y = train_data.y[idx].to(self.device)
                loss = F.cross_entropy(m.logits(reps), y, weight=weight, label_smoothing=cfg.label_smoothing)
                if cfg.entropy_weight > 0 and m.aggregator.trainable:
                    loss = loss - cfg.entropy_weight * attention_entropy(m.aggregator.last_attention, mask)
                if cfg.diversity_weight > 0:
                    loss = loss + cfg.diversity_weight * prototype_redundancy(m.prototypes)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += float(loss) * len(idx)

            ev = self.evaluate(monitor)
            key = (ev["f1"], -ev["loss"])
            if best_key is None or key > best_key:
                best_key, best_state, best_epoch, stale = key, clone_state(m), epoch, 0
            else:
                stale += 1
            history.append({"epoch": epoch, "train_loss": total / len(train_data), "monitor_f1": ev["f1"],
                            "monitor_loss": ev["loss"], "lr": opt.param_groups[0]["lr"],
                            "temperature": float(m.temperature)})
            if epoch == 1 or epoch % log_every == 0:
                self.log(f"epoch {epoch:4d} | loss {total / len(train_data):.4f} | "
                         f"monitor F1 {ev['f1']:.4f} | best epoch {best_epoch}")
            if sched is not None:
                sched.step(ev["f1"]) if cfg.scheduler == "plateau" else sched.step()
            if cfg.grad_patience and stale >= cfg.grad_patience:
                self.log(f"Early stopping at epoch {epoch} (best {best_epoch})")
                break
        m.load_state_dict(best_state)
        return history
