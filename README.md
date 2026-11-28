# EPMIL-v2: Evolving Prototype-based Multiple Instance Learning for Whole Slide Images

**EPMIL-v2** is the second version of [EP-MIL](https://github.com/AICAN-Research/EP-MIL), a low-cost, gradient-free method for slide-level classification of whole slide images (WSIs), introduced in:

> Oskouei S. et al. *Low-Cost Lung Cancer Classification in WSIs Using a Foundation Model and Evolving Prototypes.* Algorithms 2025, 18, 769. https://doi.org/10.3390/a18120769

Version 2 is a modular rewrite. It keeps the original method and adds the extensions proposed in the paper's future work, plus gradient-based and hybrid training, more aggregation strategies, a choice of pathology foundation models, and flexible magnification/MPP settings.

---

## How EP-MIL works

1. **Tissue segmentation.** A FusionUNet model (`infer.py`) segments tissue at a chosen resolution.
2. **Tiling.** Tiles are cut at a target magnification or MPP. Only tiles with more than *x* % tissue are kept.
3. **Feature extraction.** A pathology foundation model (H-optimus, UNI, Virchow, …) embeds each tile.
4. **Bag aggregation.** Each slide's tile features are pooled into one vector (the original method uses the mean) or into a set of vectors.
5. **Prototype classification.** Each class has *K* prototypes, and a slide gets the class of its nearest prototype.
6. **Evolutionary training.** A gradient-free genetic algorithm evolves the prototypes. It uses tournament selection, uniform crossover, Gaussian mutation and elitism. Fitness is macro F1.
7. **Explainability.** Every tile is assigned to its nearest prototype. This produces a class heatmap whose intensity shows relative proximity.

The approach is very cheap to train and run: in the paper, roughly 74k FLOPs per slide and under 200 MB of RAM. It also generalised well under stain and scanner shift.

---

## Features

| Category | Options |
|---|---|
| **Feature extractors** | `h-optimus-0`, `h-optimus-1`, `h0-mini`, `uni`, `uni2-h`, `virchow`, `virchow2`, `gigapath`, `phikon`, `phikon-v2`, `dinov2-b`, `resnet50`, any `timm:<model>` or `hf:<repo>` |
| **Resolution** | Separate MPP for segmentation and for feature extraction; magnification (×40, ×20, ×10, ×5, …) or an explicit µm/px |
| **Aggregation** | `mean` (original), `max`, `min`, `median`, `meanmax`, `topk_mean`, `lse` (log-sum-exp), `moments` (mean/std/skew/kurtosis/min/max/median), `cluster` (k-means centroid sets), `attention` (gated, multi-head, regularised) |
| **Distances** | `euclidean` (original), `sqeuclidean`, `cosine`, `manhattan` |
| **Set distances** | `chamfer`, `one_sided_chamfer`, `hausdorff`, `avg_hausdorff` (used for set representations) |
| **Optimisers** | `evolution` (original), `gradient`, `hybrid` (evolution followed by gradient refinement) |
| **Feature transforms** | L2 normalisation, patch- or slide-level z-scoring, PCA |
| **Monitoring** | Macro or weighted F1 for both fitness and validation-based model selection |
| **Outputs** | Predictions CSV, metrics (F1, accuracy, balanced accuracy, AUC, confusion matrix), calibrated probabilities, heatmaps, QuPath GeoJSON |

### Future-work items from the paper, now implemented

- [x] Per-slide unsupervised clustering into *K* morphological sub-populations, giving a set of centroid vectors (`--aggregation cluster`)
- [x] Set-based distances (Chamfer, Hausdorff) between slide sets and prototype sets (`--set-distance`)
- [x] Higher-order statistics aggregation (`--aggregation moments`)
- [x] Trainable attention regularised against overfitting (`--aggregation attention`, with dropout, entropy penalty, patch dropout and weight decay)
- [x] Multi-class support for harder tasks, such as adenocarcinoma subtypes

---

## Installation

```bash
git clone https://github.com/SoroushOskouei/EPMIL-v2.git
cd EPMIL-v2
pip install -r requirements.txt
```

**Requirements**
- Python ≥ 3.10 (required by `infer.py`).
- The [OpenSlide](https://openslide.org/download/) system library, in addition to `openslide-python`.
- Gated foundation models (UNI, Virchow, H-optimus, GigaPath, …) require you to accept their terms on Hugging Face and then run `huggingface-cli login`.
- A FusionUNet tissue segmentation checkpoint (default path `weights/best_fusion_unet.pt`).

---

## Project structure

```
EPMIL-v2/
├── infer.py                 # FusionUNet tissue segmentation (standalone CLI, also imported)
├── requirements.txt
├── configs/
│   ├── paper.yaml           # original EP-MIL settings
│   ├── clusters_chamfer.yaml
│   └── attention_hybrid.yaml
└── epmil/
    ├── cli.py               # entry point: python -m epmil ...
    ├── config.py            # all options (dataclasses -> CLI flags)
    ├── segmentation.py      # wraps infer.py
    ├── tiling.py            # tissue mask -> tile grid at any MPP
    ├── extractors.py        # foundation model registry
    ├── preprocess.py        # segmentation + tiling + feature extraction
    ├── transforms.py        # L2 / z-score / PCA
    ├── aggregation.py       # pooling and set representations
    ├── distances.py         # point and set distances
    ├── metrics.py           # batched F1 for whole populations
    ├── model.py             # prototype classifier
    ├── evolution.py         # genetic optimiser
    ├── gradient.py          # gradient / hybrid optimiser, temperature calibration
    ├── train.py
    ├── predict.py
    └── explain.py           # heatmaps + GeoJSON
```

---

## Data format

A single CSV describes all slides:

```csv
slide_id,path,label,split
S001,/data/wsi/S001.svs,AC,train
S002,/data/wsi/S002.svs,SCC,train
S003,/data/wsi/S003.svs,AC,val
S004,/data/wsi/S004.svs,SCC,test
```

- `split` is `train`, `val` or `test`. Validation is used for model selection.
- If `slide_id` is empty, it is taken from the file name.
- Any slide format OpenSlide can read is supported.

---

## Quick start

### 1. Preprocess: segmentation, tiling and feature extraction

```bash
python -m epmil preprocess \
    --csv slides.csv --out-dir work \
    --seg-checkpoint weights/best_fusion_unet.pt --seg-mpp 4 \
    --magnification 5 --tile-size 224 --min-tissue-frac 0.25 \
    --extractor h-optimus-0
```

This writes `work/features/<slide_id>.pt` (features, tile coordinates and metadata) and `work/masks/<slide_id>_mask.png`.

To use a different resolution or model:

```bash
--feature-mpp 0.5                 # instead of --magnification
--extractor uni2-h                # or virchow2, gigapath, timm:<id>, hf:<repo>
--max-tiles-per-slide 4000        # random cap for very large slides
```

Run `python -m epmil extractors` to list the available models.

### 2. Train

Original EP-MIL settings:

```bash
python -m epmil train --config configs/paper.yaml \
    --csv slides.csv --features-dir work/features --out-dir runs/paper
```

Set representation with cluster centroids and Chamfer distance:

```bash
python -m epmil train --config configs/clusters_chamfer.yaml \
    --csv slides.csv --features-dir work/features --out-dir runs/clusters
```

Max pooling trained with gradients:

```bash
python -m epmil train --csv slides.csv --features-dir work/features \
    --aggregation max --optimizer gradient --out-dir runs/max_grad
```

Settings are read from the dataclass defaults first, then the `--config` file, then command-line flags, with later sources taking priority. Pass `none` to unset an optional value, for example `--pca-dim none`.

### 3. Predict and explain

```bash
python -m epmil predict --checkpoint runs/paper/epmil.pt \
    --csv slides.csv --split test --features-dir work/features \
    --out-dir predictions --explain
```

If a slide has no feature file yet, its features are extracted on the fly. The same extractor and MPP used at training time are applied.

You can also predict a single slide:

```bash
python -m epmil predict --checkpoint runs/paper/epmil.pt --wsi slide.svs --explain
```

---

## Main options

### Preprocessing

| Flag | Default | Description |
|---|---|---|
| `--seg-mpp` | `4.0` | Resolution for tissue segmentation (µm/px) |
| `--seg-threshold` | checkpoint | Tissue probability threshold |
| `--seg-tta / --no-seg-tta` | on | Flip test-time augmentation |
| `--magnification` | `5` | Feature magnification (×40 ≈ 0.25 µm/px) |
| `--feature-mpp` | – | Explicit feature MPP; overrides `--magnification` |
| `--tile-size` | `224` | Tile size in pixels at the feature MPP |
| `--min-tissue-frac` | `0.25` | Minimum tissue fraction per tile |
| `--extractor` | `h-optimus-0` | Foundation model |
| `--token-pooling` | `auto` | `cls`, `mean` or `cls+mean`, for token-output models |

### Representation

| Flag | Default | Description |
|---|---|---|
| `--aggregation` | `mean` | See the Features table |
| `--moments` | `mean,std` | Statistics used when `--aggregation moments` |
| `--n-clusters` | `8` | Set size when `--aggregation cluster` |
| `--attn-heads` | `1` | Attention heads; more than 1 gives a set representation |
| `--standardize` | `slide` | `none`, `patch` or `slide` z-scoring |
| `--pca-dim` | – | Optional PCA dimensionality |
| `--max-patches` | – | Random cap on patches per slide |

### Classifier

| Flag | Default | Description |
|---|---|---|
| `--n-prototypes` | `8` | Prototypes per class |
| `--metric` | `euclidean` | Base distance |
| `--set-distance` | `chamfer` | Distance used for sets |
| `--class-reduction` | `min` | `min` (nearest prototype) or `softmin` |
| `--proto-init` | `sample` | `sample`, `sample_noise` or `kmeans` |

### Evolution (original defaults)

| Flag | Default |
|---|---|
| `--population` | `7` |
| `--generations` | `240` |
| `--elitism` | `2` |
| `--tournament-size` | `3` |
| `--crossover` | `uniform` (or `blend`, `none`) |
| `--crossover-rate` | `0.8` |
| `--swap-prob` | `0.5` |
| `--mutation-rate` | `0.3` |
| `--mutation-strength` | `0.1` |
| `--sigma-schedule` | `constant` (or `linear`, `exponential`) |
| `--fitness-metric` | `f1_macro` (or `f1_weighted`) |
| `--evo-patience` | – |

### Gradient and hybrid

| Flag | Default | Description |
|---|---|---|
| `--epochs` | `300` | Maximum epochs |
| `--lr` | `1e-3` | Learning rate |
| `--optim` | `adam` | `adam`, `adamw` or `sgd` |
| `--scheduler` | `cosine` | `none`, `cosine` or `plateau` |
| `--temperature` | auto | Softmax temperature over negative distances |
| `--entropy-weight` | `0` | Attention entropy regulariser |
| `--patch-dropout` | `0` | Fraction of patches dropped per bag during training |
| `--diversity-weight` | `0` | Penalty on redundant prototypes |
| `--grad-patience` | `50` | Early stopping on validation F1 |
| `--hybrid-keep-best` | on | Keep the evolved model if gradient refinement does worse |
| `--calibrate-temperature` | on | Fit the temperature on validation (predictions unchanged) |

Run `python -m epmil <command> --help` for the full list.

---

## Outputs

**Training** (`runs/<name>/`)
- `epmil.pt`: model, prototypes, feature transform, config and feature metadata
- `scores.json`: train and validation F1
- `history.json`: per-generation and per-epoch logs
- `train_config.json`

**Prediction** (`predictions/`)
- `predictions.csv`: predicted class, probabilities and distance per class
- `metrics.json`: F1 (macro, weighted and per class), accuracy, balanced accuracy, AUC and confusion matrix
- `heatmaps/<slide>_heatmap.png` and `<slide>_explain.png`: prototype heatmaps
- `heatmaps/<slide>_tiles.geojson`: per-tile class and proximity, importable into QuPath

---

## Changes from EP-MIL v1

- **Fitness:** macro F1 replaces macro accuracy. The best generation is selected on validation F1.
- **Feature scaling:** slide-level z-scoring is on by default, so the mutation strength (σ = 0.1) has a consistent scale. Use `--standardize none` to match v1 exactly.
- **Segmentation:** tissue segmentation uses FusionUNet instead of the "superfast segmentor".
- **Removed steps:** no tumor-only filtering and no LoRA finetuning. Features come from frozen foundation models.
- **Exposed details:** the tournament size and the per-prototype swap probability are now configurable, with defaults 3 and 0.5.
- **New in v2:** set representations, set distances, extra aggregations, gradient and hybrid optimisers, multiple foundation models, configurable MPP/magnification, temperature calibration and QuPath export.

---

## Citation

If you use this code, please cite:

```bibtex
@article{oskouei2025epmil,
  title   = {Low-Cost Lung Cancer Classification in WSIs Using a Foundation Model and Evolving Prototypes},
  author  = {Oskouei, Soroush and Pedersen, Andr{\'e} and Valla, Marit and Dale, Vibeke Grotnes and
             Wahl, Sissel Gyrid Freim and Haugum, Mats Dehli and Ytterhus, Borgny and
             Ramnefjell, Maria Paula and Akslen, Lars Andreas and Kiss, Gabriel and Sorger, Hanne},
  journal = {Algorithms},
  volume  = {18},
  number  = {12},
  pages   = {769},
  year    = {2025},
  doi     = {10.3390/a18120769}
}
```

EPMIL-v2 extends the original implementation at https://github.com/AICAN-Research/EP-MIL. Please also cite the foundation model you use for feature extraction.

---

## License

Choose a license for this repository, for example MIT or Apache-2.0. Each foundation model has its own license, and several are non-commercial or research-only. Check them before use.
