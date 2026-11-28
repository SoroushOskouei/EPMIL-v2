"""Training entry point: features -> transform -> aggregation -> evolution / gradient / hybrid."""
from __future__ import annotations

import os
from dataclasses import asdict

import torch

from .aggregation import build_aggregator
from .config import TrainConfig
from .evolution import EvolutionaryOptimizer
from .gradient import GradientOptimizer, SlideData, calibrate_temperature
from .model import build_model
from .transforms import FeatureTransform
from .utils import clone_state, read_slide_csv, resolve_device, save_json, set_seed, subsample_bag


def load_bags(rows, features_dir, class_index, max_patches, seed):
    bags, ys, ids, metas = [], [], [], []
    for r in rows:
        sid = r["slide_id"]
        if r.get("label") not in class_index:
            print(f"[{sid}] label {r.get('label')!r} not in classes - skipped")
            continue
        path = os.path.join(features_dir, f"{sid}.pt")
        if not os.path.exists(path):
            print(f"[{sid}] no features at {path} - skipped")
            continue
        d = torch.load(path, map_location="cpu", weights_only=False)
        if d["features"].shape[0] == 0:
            continue
        bags.append(subsample_bag(d["features"], max_patches, seed, sid))
        ys.append(class_index[r["label"]])
        ids.append(sid)
        metas.append(d["meta"])
    return bags, torch.tensor(ys, dtype=torch.long), ids, metas


def _check_meta(metas):
    keys = ("extractor", "feature_mpp", "tile_size", "dim")
    first = {k: metas[0].get(k) for k in keys}
    for m in metas[1:]:
        if any(m.get(k) != first[k] for k in keys):
            print(f"WARNING: feature files differ in {keys}: {first} vs {[m.get(k) for k in keys]}")
            break


def train(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    rows = read_slide_csv(cfg.csv)
    classes = ([c.strip() for c in cfg.classes.split(",")] if cfg.classes
               else sorted({r["label"] for r in rows if r.get("label")}))
    if len(classes) < 2:
        raise ValueError("Need at least two classes")
    cidx = {c: i for i, c in enumerate(classes)}
    tr_rows = [r for r in rows if r.get("split", "").lower() == "train"]
    va_rows = [r for r in rows if r.get("split", "").lower() in ("val", "valid", "validation")]

    bags_tr, y_tr, ids_tr, metas = load_bags(tr_rows, cfg.features_dir, cidx, cfg.max_patches, cfg.seed)
    bags_va, y_va, ids_va, _ = load_bags(va_rows, cfg.features_dir, cidx, cfg.max_patches, cfg.seed)
    if not bags_tr:
        raise ValueError("No training slides with features found")
    for c, name in enumerate(classes):
        if int((y_tr == c).sum()) == 0:
            raise ValueError(f"No training slides for class {name}")
    _check_meta(metas)
    has_val = len(bags_va) > 0
    print(f"Classes {classes} | train {len(bags_tr)} | val {len(bags_va)} | device {device}")
    if not has_val:
        print("WARNING: no validation split - model selection falls back to training F1.")

    trainable = cfg.aggregation == "attention"
    if trainable and cfg.optimizer == "evolution":
        raise ValueError("aggregation=attention is learned by gradients: use --optimizer gradient or hybrid")
    if trainable and cfg.standardize == "slide":
        print("standardize=slide is undefined for a trainable aggregator; using 'patch'.")
        cfg.standardize = "patch"

    transform = FeatureTransform(cfg.standardize, cfg.l2_normalize, cfg.pca_dim, cfg.pca_fit_patches,
                                 cfg.seed).fit_patch(bags_tr)
    bags_tr = [transform.patch(b).half() for b in bags_tr]
    bags_va = [transform.patch(b).half() for b in bags_va]
    dim = bags_tr[0].shape[1]
    aggregator = build_aggregator(cfg, dim).to(device)
    model = build_model(cfg, len(classes), aggregator, dim).to(device)
    print(f"Aggregation {cfg.aggregation}: patch dim {dim} -> representation "
          f"{aggregator.set_size} x {aggregator.out_dim(dim)}")

    @torch.no_grad()
    def static_reps(bags):
        aggregator.eval()
        return torch.stack([aggregator(b.to(device).float()) for b in bags]) if bags else None

    if trainable:
        data_tr = SlideData(y_tr, bags=bags_tr)
        data_va = SlideData(y_va, bags=bags_va) if has_val else None
        init_tr, init_va = static_reps(bags_tr), static_reps(bags_va)   # untrained attention ≈ mean
    else:
        init_tr, init_va = static_reps(bags_tr), static_reps(bags_va)
        if cfg.standardize == "slide":
            transform.fit_slide(init_tr)
            init_tr = transform.slide(init_tr)
            init_va = transform.slide(init_va) if init_va is not None else None
        data_tr = SlideData(y_tr, reps=init_tr)
        data_va = SlideData(y_va, reps=init_va) if has_val else None

    yd_tr, yd_va = y_tr.to(device), (y_va.to(device) if has_val else None)
    history, extra = {}, {}
    evo = EvolutionaryOptimizer(model, cfg, device)
    if cfg.optimizer in ("evolution", "hybrid"):
        best, history["evolution"], extra["best_generation"] = evo.run(init_tr, yd_tr, init_va, yd_va)
        model.prototypes.data.copy_(best)
    else:
        model.prototypes.data.copy_(evo.init_population(init_tr, yd_tr, 1)[0])

    grad = GradientOptimizer(model, cfg, device)
    monitor = data_va if has_val else data_tr
    if cfg.optimizer in ("gradient", "hybrid"):
        snapshot, before = clone_state(model), grad.evaluate(monitor)["f1"]
        history["gradient"] = grad.fit(data_tr, data_va)
        after = grad.evaluate(monitor)["f1"]
        if cfg.optimizer == "hybrid" and cfg.hybrid_keep_best and before > after:
            print(f"Gradient refinement lowered monitor F1 ({before:.4f} -> {after:.4f}); keeping evolved model.")
            model.load_state_dict(snapshot)

    if has_val and cfg.calibrate_temperature:
        extra["temperature"] = calibrate_temperature(model, grad.evaluate(data_va)["dist"], y_va)

    ev_tr = grad.evaluate(data_tr)
    scores = {"train_f1_macro": ev_tr["f1_macro"], "train_f1_weighted": ev_tr["f1_weighted"], **extra}
    if has_val:
        ev_va = grad.evaluate(data_va)
        scores.update(val_f1_macro=ev_va["f1_macro"], val_f1_weighted=ev_va["f1_weighted"])
    print("Final:", {k: round(v, 4) if isinstance(v, float) else v for k, v in scores.items()})

    ckpt_path = os.path.join(cfg.out_dir, "epmil.pt")
    torch.save({"format": "epmil/1", "config": asdict(cfg), "classes": classes, "dim": dim,
                "transform": transform.state_dict(), "model_state": model.state_dict(),
                "feature_meta": metas[0], "scores": scores, "train_ids": ids_tr, "val_ids": ids_va},
               ckpt_path)
    save_json(asdict(cfg), os.path.join(cfg.out_dir, "train_config.json"))
    save_json(scores, os.path.join(cfg.out_dir, "scores.json"))
    save_json(history, os.path.join(cfg.out_dir, "history.json"))
    print(f"Saved {ckpt_path}")
