"""Configuration for EP-MIL.

Precedence: dataclass defaults < --config YAML/JSON < command-line flags.
On the command line, pass `none` to set an optional value to None.
"""
from __future__ import annotations

import argparse
import json
import typing
from dataclasses import dataclass, fields
from typing import Optional

MOMENT_NAMES = ("mean", "std", "skew", "kurt", "min", "max", "median")

CHOICES = {
    "token_pooling": ("auto", "cls", "mean", "cls+mean"),
    "standardize": ("none", "patch", "slide"),
    "aggregation": ("mean", "max", "min", "median", "meanmax", "topk_mean", "lse",
                    "moments", "cluster", "attention"),
    "metric": ("euclidean", "sqeuclidean", "cosine", "manhattan"),
    "set_distance": ("chamfer", "one_sided_chamfer", "hausdorff", "avg_hausdorff"),
    "class_reduction": ("min", "softmin"),
    "proto_init": ("sample", "sample_noise", "kmeans"),
    "optimizer": ("evolution", "gradient", "hybrid"),
    "fitness_metric": ("f1_macro", "f1_weighted"),
    "crossover": ("uniform", "blend", "none"),
    "sigma_schedule": ("constant", "linear", "exponential"),
    "optim": ("adam", "adamw", "sgd"),
    "scheduler": ("none", "cosine", "plateau"),
}


def mag_to_mpp(mag: float) -> float:
    """Objective magnification -> µm/px with the usual convention (×40 ≈ 0.25 µm/px, ×5 ≈ 2.0 µm/px)."""
    return 10.0 / float(mag)


def _check_choices(cfg) -> None:
    for f in fields(cfg):
        if f.name in CHOICES and getattr(cfg, f.name) not in CHOICES[f.name]:
            raise ValueError(f"--{f.name.replace('_', '-')} must be one of {CHOICES[f.name]}, "
                             f"got {getattr(cfg, f.name)!r}")


@dataclass
class PreprocessConfig:
    csv: str = ""                          # columns: slide_id, path [, label, split]
    out_dir: str = "work"                  # writes <out_dir>/features/*.pt and <out_dir>/masks/*.png
    # --- tissue segmentation (infer.py / FusionUNet) ---
    seg_checkpoint: str = "weights/best_fusion_unet.pt"
    seg_mpp: float = 4.0                   # resolution the segmentation runs at
    seg_tile_size: Optional[int] = None    # default: checkpoint img_size
    seg_overlap: int = 100
    seg_batch_size: int = 8
    seg_threshold: Optional[float] = None  # default: checkpoint threshold or 0.5
    seg_tta: bool = True
    seg_min_tissue_area: float = 20000.0   # µm²
    seg_min_hole_area: float = 10000.0     # µm²
    base_mpp_override: Optional[float] = None
    # --- tiling for feature extraction ---
    magnification: float = 5.0             # paper: ×5
    feature_mpp: Optional[float] = None    # overrides magnification if given
    tile_size: int = 224                   # px at the feature MPP
    tile_overlap: int = 0
    min_tissue_frac: float = 0.25          # paper: >25 % tissue
    max_tiles_per_slide: Optional[int] = None
    # --- feature extractor ---
    extractor: str = "h-optimus-0"         # see `python -m epmil extractors`
    input_size: Optional[int] = None       # model input; default from the model config
    token_pooling: str = "auto"            # for token outputs: auto | cls | mean | cls+mean
    batch_size: int = 64
    num_workers: int = 4
    amp: bool = True
    device: str = "auto"
    overwrite: bool = False
    seed: int = 0

    def __post_init__(self):
        _check_choices(self)

    @property
    def resolved_feature_mpp(self) -> float:
        return float(self.feature_mpp) if self.feature_mpp else mag_to_mpp(self.magnification)


@dataclass
class TrainConfig:
    csv: str = ""                          # columns: slide_id, label, split (train/val[/test])
    features_dir: str = "work/features"
    out_dir: str = "runs/epmil"
    classes: Optional[str] = None          # comma-separated order; default: sorted labels
    seed: int = 0
    device: str = "auto"
    # --- feature transform ---
    standardize: str = "slide"             # none | patch (before pooling) | slide (after pooling)
    l2_normalize: bool = False
    pca_dim: Optional[int] = None
    pca_fit_patches: int = 50000
    max_patches: Optional[int] = None      # random cap per slide (deterministic)
    # --- aggregation ---
    aggregation: str = "mean"
    moments: str = "mean,std"              # for aggregation=moments: any of mean,std,skew,kurt,min,max,median
    topk: int = 16
    lse_r: float = 1.0
    n_clusters: int = 8                    # for aggregation=cluster (set size)
    kmeans_iters: int = 50
    attn_hidden: int = 256
    attn_heads: int = 1                    # >1 gives a set of vectors per slide
    attn_gated: bool = True
    attn_dropout: float = 0.25
    # --- prototype classifier ---
    n_prototypes: int = 8                  # per class (paper K = 8)
    metric: str = "euclidean"
    set_distance: str = "chamfer"          # used when the slide or prototype is a set
    class_reduction: str = "min"           # min (paper) | softmin
    softmin_tau: float = 1.0
    proto_init: str = "sample"             # sample (paper) | sample_noise | kmeans
    init_noise: float = 0.05
    # --- optimisation ---
    optimizer: str = "evolution"           # evolution | gradient | hybrid
    fitness_metric: str = "f1_macro"       # used for fitness and for validation monitoring
    # evolution (paper defaults)
    population: int = 7
    generations: int = 240
    elitism: int = 2
    tournament_size: int = 3
    crossover: str = "uniform"
    crossover_rate: float = 0.8
    swap_prob: float = 0.5
    mutation_rate: float = 0.3
    mutation_strength: float = 0.1
    sigma_schedule: str = "constant"
    sigma_final: float = 0.01
    margin_weight: float = 0.0             # >0 adds a distance-margin tie-breaker to fitness
    evo_patience: Optional[int] = None
    # gradient
    epochs: int = 300
    lr: float = 1e-3
    weight_decay: float = 1e-4             # applied to aggregator weights only
    optim: str = "adam"
    momentum: float = 0.9
    batch_size: int = 16
    scheduler: str = "cosine"
    temperature: Optional[float] = None    # None = auto from distance spread
    learn_temperature: bool = True
    label_smoothing: float = 0.0
    class_weighting: bool = True
    entropy_weight: float = 0.0            # attention-entropy regulariser
    patch_dropout: float = 0.0             # fraction of patches dropped per bag during training
    diversity_weight: float = 0.0          # penalises redundant prototypes within a class
    grad_patience: Optional[int] = 50
    hybrid_keep_best: bool = True
    calibrate_temperature: bool = True     # fit softmax temperature on val (does not change predictions)

    def __post_init__(self):
        _check_choices(self)
        bad = [m for m in self.moment_list if m not in MOMENT_NAMES]
        if bad or not self.moment_list:
            raise ValueError(f"--moments must be a non-empty subset of {MOMENT_NAMES}, got {self.moments!r}")
        if self.elitism >= self.population:
            raise ValueError("--elitism must be smaller than --population")
        if not 0.0 <= self.patch_dropout < 1.0:
            raise ValueError("--patch-dropout must be in [0, 1)")

    @property
    def moment_list(self) -> list[str]:
        return [m.strip() for m in self.moments.split(",") if m.strip()]


@dataclass
class PredictConfig:
    checkpoint: str = ""
    csv: Optional[str] = None              # slide_id, path [, label, split]
    wsi: Optional[str] = None              # single slide instead of a CSV
    split: Optional[str] = None            # only rows with this split (e.g. test)
    features_dir: str = "work/features"    # missing features are extracted on the fly
    out_dir: str = "predictions"
    seg_checkpoint: Optional[str] = None   # default: the one used at preprocessing
    max_patches: Optional[int] = None
    explain: bool = False
    thumb_max_side: int = 2048
    alpha_max: float = 0.75
    device: str = "auto"
    batch_size: int = 64
    num_workers: int = 4


# ----------------------------------------------------------------------
# dataclass <-> argparse
# ----------------------------------------------------------------------
_NONE = object()


def _unwrap(tp):
    if typing.get_origin(tp) is typing.Union:
        return next(a for a in typing.get_args(tp) if a is not type(None))
    return tp


def _converter(tp):
    def convert(text: str):
        return _NONE if text.lower() in ("none", "null") else tp(text)
    convert.__name__ = tp.__name__
    return convert


def add_dataclass_args(parser: argparse.ArgumentParser, cls) -> None:
    hints = typing.get_type_hints(cls)
    for f in fields(cls):
        tp = _unwrap(hints[f.name])
        flag = "--" + f.name.replace("_", "-")
        help_text = f"default: {f.default}"
        if f.name in CHOICES:
            help_text += f"; one of: {', '.join(CHOICES[f.name])}"
        if tp is bool:
            parser.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction,
                                default=None, help=help_text)
        else:
            parser.add_argument(flag, dest=f.name, type=_converter(tp), default=None, help=help_text)


def load_config_file(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        if path.lower().endswith((".yaml", ".yml")):
            import yaml
            return yaml.safe_load(f) or {}
        return json.load(f)


def build_config(cls, args: argparse.Namespace):
    hints = typing.get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    values: dict = {}
    if getattr(args, "config", None):
        values = dict(load_config_file(args.config))
        unknown = sorted(set(values) - names)
        if unknown:
            raise ValueError(f"Unknown keys in {args.config}: {unknown}")
        for k, v in values.items():  # YAML reads "1e-3" as a string
            tp = _unwrap(hints[k])
            if v is not None and tp in (int, float) and not isinstance(v, bool):
                values[k] = tp(v)
    for name in names:
        v = getattr(args, name, None)
        if v is _NONE:
            values[name] = None
        elif v is not None:
            values[name] = v
    return cls(**values)
