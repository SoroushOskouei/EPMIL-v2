"""Evolutionary optimisation of prototypes (paper Sections 2.4.3-2.4.6), fitness = F1."""
from __future__ import annotations

import torch

from .aggregation import kmeans
from .metrics import f1_score_batched, mean_margin


class EvolutionaryOptimizer:
    def __init__(self, model, cfg, device, log=print):
        self.model, self.cfg, self.device, self.log = model, cfg, device, log
        self.gen = torch.Generator().manual_seed(cfg.seed)
        self.average = "macro" if cfg.fitness_metric == "f1_macro" else "weighted"

    # ---------------- initialisation ----------------
    def init_population(self, reps, y, size):
        """Paper: each prototype = representation of a random training slide of its class."""
        cfg = self.cfg
        C, M = self.model.prototypes.shape[:2]
        reps_cpu, y_cpu = reps.detach().float().cpu(), y.cpu()
        K, D = reps_cpu.shape[1:]
        pop = torch.empty(size, C, M, K, D)
        if cfg.proto_init == "kmeans" and K == 1:
            for c in range(C):
                pop[:, c, :, 0] = kmeans(reps_cpu[y_cpu == c, 0], M, cfg.kmeans_iters, cfg.seed + c)
            if size > 1:
                pop[1:] += cfg.init_noise * torch.randn(pop[1:].shape, generator=self.gen)
        else:
            if cfg.proto_init == "kmeans":
                self.log("proto_init=kmeans needs single-vector representations; using 'sample'.")
            for c in range(C):
                idx = torch.nonzero(y_cpu == c).flatten()
                if idx.numel() == 0:
                    raise ValueError(f"No training slides for class index {c}")
                pop[:, c] = reps_cpu[idx[torch.randint(idx.numel(), (size, M), generator=self.gen)]]
            if cfg.proto_init == "sample_noise":
                pop += cfg.init_noise * torch.randn(pop.shape, generator=self.gen)
        return pop.to(self.device)

    # ---------------- fitness ----------------
    @torch.no_grad()
    def evaluate(self, pop, reps, y):
        cd = self.model.population_class_distances(reps, pop)            # (P, S, C)
        f1 = f1_score_batched(y, cd.argmin(-1), self.model.n_classes, self.average)
        fit = f1 + self.cfg.margin_weight * mean_margin(cd, y) if self.cfg.margin_weight else f1
        return fit, f1

    # ---------------- operators ----------------
    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen).to(self.device)

    def _tournament(self, fit):
        P = fit.shape[0]
        idx = torch.randperm(P, generator=self.gen)[: min(self.cfg.tournament_size, P)]
        return int(idx[fit.cpu()[idx].argmax()])

    def _crossover(self, a, b):
        cfg = self.cfg
        if cfg.crossover == "none" or float(torch.rand(1, generator=self.gen)) >= cfg.crossover_rate:
            return a.clone(), b.clone()
        C, M = a.shape[:2]
        if cfg.crossover == "uniform":   # swap whole prototypes between parents
            m = (self._rand(C, M) < cfg.swap_prob)[..., None, None]
            return torch.where(m, b, a), torch.where(m, a, b)
        alpha = self._rand(C, M, 1, 1)   # blend: random convex combination per prototype
        return alpha * a + (1 - alpha) * b, (1 - alpha) * a + alpha * b

    def _mutate(self, x, sigma):
        C, M, K, D = x.shape
        m = (self._rand(C, M, K, 1) < self.cfg.mutation_rate).float()
        noise = torch.randn(C, M, K, D, generator=self.gen).to(self.device)
        return x + m * sigma * noise

    def sigma_at(self, g):
        cfg = self.cfg
        t = g / max(cfg.generations - 1, 1)
        s0, s1 = cfg.mutation_strength, cfg.sigma_final
        if cfg.sigma_schedule == "linear":
            return s0 + (s1 - s0) * t
        if cfg.sigma_schedule == "exponential":
            return s0 * (s1 / s0) ** t
        return s0

    # ---------------- main loop ----------------
    def run(self, reps_tr, y_tr, reps_va=None, y_va=None):
        """Fitness on train; the best generation is chosen by validation F1 (ties -> train fitness)."""
        cfg = self.cfg
        P = cfg.population
        pop = self.init_population(reps_tr, y_tr, P)
        fit, f1 = self.evaluate(pop, reps_tr, y_tr)
        best, best_key, best_gen, stale, history = None, None, 0, 0, []
        log_every = max(1, cfg.generations // 20)

        for g in range(cfg.generations + 1):
            order = torch.argsort(fit, descending=True)
            champ = pop[order[0]]
            tr_fit, tr_f1 = float(fit[order[0]]), float(f1[order[0]])
            va_f1 = None
            if reps_va is not None:
                va_f1 = float(self.evaluate(champ.unsqueeze(0), reps_va, y_va)[1][0])
                key = (va_f1, tr_fit)
            else:
                key = (tr_fit,)
            if best_key is None or key > best_key:
                best_key, best, best_gen, stale = key, champ.clone(), g, 0
            else:
                stale += 1
            history.append({"generation": g, "train_fitness": tr_fit, "train_f1": tr_f1,
                            "val_f1": va_f1, "pop_mean_fitness": float(fit.mean()),
                            "sigma": self.sigma_at(g)})
            if g % log_every == 0 or g == cfg.generations:
                self.log(f"gen {g:4d} | train F1 {tr_f1:.4f} | val F1 "
                         f"{'-' if va_f1 is None else f'{va_f1:.4f}'} | best gen {best_gen}")
            if g == cfg.generations or (cfg.evo_patience and stale >= cfg.evo_patience):
                break

            sigma = self.sigma_at(g)
            children = [pop[i].clone() for i in order[: cfg.elitism].tolist()]   # elitism
            while len(children) < P:
                c1, c2 = self._crossover(pop[self._tournament(fit)], pop[self._tournament(fit)])
                children.append(self._mutate(c1, sigma))
                if len(children) < P:
                    children.append(self._mutate(c2, sigma))
            pop = torch.stack(children)
            fit, f1 = self.evaluate(pop, reps_tr, y_tr)

        self.log(f"Evolution done: best generation {best_gen}, key {best_key}")
        return best, history, best_gen
