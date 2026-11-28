"""Pathology foundation models as patch feature extractors.

Gated Hugging Face models (UNI, Virchow, H-optimus, GigaPath, …) need `huggingface-cli login`
and accepted model terms. Any timm model: `timm:<name or hf-hub:id>`; any HF model: `hf:<repo>`.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
HOPTIMUS_MEAN, HOPTIMUS_STD = (0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)

REGISTRY = {
    "uni":         {"src": "timm", "id": "hf-hub:MahmoodLab/uni",
                    "kw": {"init_values": 1e-5, "dynamic_img_size": True}},
    "uni2-h":      {"src": "timm", "id": "hf-hub:MahmoodLab/UNI2-h", "kw": "uni2"},
    "h-optimus-0": {"src": "timm", "id": "hf-hub:bioptimus/H-optimus-0",
                    "kw": {"init_values": 1e-5, "dynamic_img_size": False},
                    "mean": HOPTIMUS_MEAN, "std": HOPTIMUS_STD},
    "h-optimus-1": {"src": "timm", "id": "hf-hub:bioptimus/H-optimus-1",
                    "kw": {"init_values": 1e-5, "dynamic_img_size": False}},
    "h0-mini":     {"src": "timm", "id": "hf-hub:bioptimus/H0-mini", "kw": "swiglu", "pool": "cls+mean"},
    "virchow":     {"src": "timm", "id": "hf-hub:paige-ai/Virchow", "kw": "swiglu", "pool": "cls+mean"},
    "virchow2":    {"src": "timm", "id": "hf-hub:paige-ai/Virchow2", "kw": "swiglu", "pool": "cls+mean"},
    "gigapath":    {"src": "timm", "id": "hf_hub:prov-gigapath/prov-gigapath", "kw": {}},
    "phikon":      {"src": "hf", "id": "owkin/phikon", "pool": "cls"},
    "phikon-v2":   {"src": "hf", "id": "owkin/phikon-v2", "pool": "cls"},
    "dinov2-b":    {"src": "timm", "id": "vit_base_patch14_dinov2.lvd142m",
                    "kw": {"img_size": 224, "num_classes": 0}},
    "resnet50":    {"src": "torchvision"},
}


def list_extractors() -> str:
    lines = [f"  {k:<12} {v.get('id', 'torchvision ImageNet')}" for k, v in REGISTRY.items()]
    return "\n".join(["Available extractors:", *lines,
                      "  timm:<name>  any timm model (num_classes=0)",
                      "  hf:<repo>    any transformers AutoModel (CLS token)"])


def _timm_kwargs(kw):
    if kw in ("uni2", "swiglu"):
        import timm
        swiglu = {"mlp_layer": timm.layers.SwiGLUPacked, "act_layer": nn.SiLU}
        if kw == "swiglu":
            return swiglu
        return {"img_size": 224, "patch_size": 14, "depth": 24, "num_heads": 24, "init_values": 1e-5,
                "embed_dim": 1536, "mlp_ratio": 2.66667 * 2, "num_classes": 0, "no_embed_class": True,
                "reg_tokens": 8, "dynamic_img_size": True, **swiglu}
    return dict(kw)


class _HFBackbone(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(pixel_values=x).last_hidden_state


def pool_tokens(out, mode: str, n_prefix: int) -> torch.Tensor:
    if isinstance(out, (tuple, list)):
        out = out[0]
    if out.ndim == 2:
        return out
    if out.ndim == 4:                      # CNN feature map
        return out.mean((2, 3))
    cls, patches = out[:, 0], out[:, n_prefix:]
    if mode == "cls":
        return cls
    if mode == "mean":
        return patches.mean(1)
    return torch.cat([cls, patches.mean(1)], dim=1)


@dataclass
class FeatureExtractor:
    name: str
    model: nn.Module
    mean: tuple
    std: tuple
    input_size: int
    token_pooling: str
    n_prefix: int
    dim: int = 0

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: normalised (B, 3, H, W). Returns (B, dim)."""
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear",
                              align_corners=False, antialias=x.device.type != "mps")
        return pool_tokens(self.model(x), self.token_pooling, self.n_prefix)


def build_extractor(name: str, device: torch.device, input_size=None, token_pooling="auto") -> FeatureExtractor:
    key = name.lower()
    if key.startswith("timm:"):
        spec = {"src": "timm", "id": name[5:], "kw": {"num_classes": 0}}
    elif key.startswith("hf:"):
        spec = {"src": "hf", "id": name[3:], "pool": "cls"}
    elif key in REGISTRY:
        spec = REGISTRY[key]
    else:
        raise ValueError(f"Unknown extractor '{name}'.\n{list_extractors()}")

    mean, std, size, n_prefix = IMAGENET_MEAN, IMAGENET_STD, 224, 1
    if spec["src"] == "timm":
        import timm
        model = timm.create_model(spec["id"], pretrained=True, **_timm_kwargs(spec.get("kw", {})))
        dc = timm.data.resolve_data_config({}, model=model)
        mean, std, size = tuple(dc["mean"]), tuple(dc["std"]), int(dc["input_size"][-1])
        n_prefix = int(getattr(model, "num_prefix_tokens", 1))
    elif spec["src"] == "hf":
        from transformers import AutoImageProcessor, AutoModel
        model = _HFBackbone(AutoModel.from_pretrained(spec["id"]))
        try:
            proc = AutoImageProcessor.from_pretrained(spec["id"])
            mean, std = tuple(proc.image_mean), tuple(proc.image_std)
        except Exception:
            pass
    else:
        from torchvision.models import ResNet50_Weights, resnet50
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Identity()

    mean, std = tuple(spec.get("mean", mean)), tuple(spec.get("std", std))
    pooling = spec.get("pool", "cls") if token_pooling == "auto" else token_pooling
    ext = FeatureExtractor(name, model.eval().to(device), mean, std, int(input_size or size), pooling, n_prefix)
    ext.dim = int(ext(torch.zeros(1, 3, ext.input_size, ext.input_size, device=device)).shape[-1])
    return ext
