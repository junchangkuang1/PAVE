# PAVL Reproduction

PyTorch reproduction of **PAVL: Enhancing Feature Prototype Alignment with Vision-Language Model for Semi-Supervised Medical Image Segmentation**.

This repository implements the paper's semi-supervised 3D medical image segmentation framework with:

- **V-Net** segmentation backbone.
- **Unified Representation Matching (URM)** for student-teacher voxel-level feature/logit alignment.
- **Prototype Alignment (PA)** with uncertainty-aware prototype sampling and squared Wasserstein-2 distance.
- **Embedding Fusion CLIP (EFCLIP)** for text-guided visual semantic contrast.
- Mean-teacher semi-supervised training with labeled and unlabeled 3D volumes.
- BraTS2019 FLAIR and CT-style preprocessing utilities.

> Note: The paper does not provide all implementation minutiae, such as exact sampler internals, optimizer schedule, CLIP prompt variants, and percentile thresholds for prototype sampling. Values explicitly reported by the paper are used directly; unspecified parts are implemented as reasonable, documented assumptions.

## Paper-Specified Settings

From the paper:

- Backbone: V-Net.
- Framework components: URM, PA, EFCLIP.
- Optimizer: SGD.
- Learning rate: `0.01`.
- Weight decay: `0.0001`.
- Training length: `8000` iterations.
- Hardware: NVIDIA RTX 4090.
- Label ratios: `10%` and `20%` labeled data.
- BraTS2019: use FLAIR only, binary segmentation, center crop to `96 x 96 x 96`.
- In-house CT: resample to `160 x 160 x 120`.
- Loss weights: `alpha = 0.2` for URM, `beta = 0.3` for EFCLIP.
- Metrics: Dice, Jaccard, 95HD.

## Repository Structure

```text
pavl-reproduction/
  configs/                  # 10% and 20% BraTS/CT experiment configs
  pavl/
    data/                   # NPZ dataset, transforms, two-stream sampler
    models/                 # V-Net and PAVL modules
    utils/                  # EMA, metrics, seed, ramp-up
    losses.py               # supervised, consistency, URM, PA, EFCLIP losses
  scripts/
    train.py                # semi-supervised mean-teacher training
    evaluate.py             # Dice/Jaccard/95HD evaluation
    infer.py                # inference for preprocessed NPZ
  tools/
    preprocess_brats2019.py # BraTS FLAIR to NPZ
    preprocess_ct.py        # CT image/mask resample to NPZ
    make_splits.py          # labeled/unlabeled/val/test manifest
    precompute_clip_text.py # CLIP text embedding cache
```

## Installation

```bash
conda create -n pavl python=3.10 -y
conda activate pavl

# Install PyTorch following your CUDA version from https://pytorch.org/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

The code runs on CPU for smoke tests, but full 3D training is intended for a CUDA GPU such as RTX 4090.

## Data Format

Training uses compressed NPZ files:

```text
case_001.npz
  image: float32 array shaped [D, H, W]
  label: uint8/int64 array shaped [D, H, W], optional for unlabeled cases
```

The split manifest is JSON:

```json
{
  "train": [
    {"case": "case_001", "image": "/abs/path/case_001.npz", "labeled": true},
    {"case": "case_002", "image": "/abs/path/case_002.npz", "labeled": false}
  ],
  "val": [],
  "test": []
}
```

## Preprocessing

### BraTS2019

The paper uses FLAIR only and binary tumor segmentation.

```bash
python tools/preprocess_brats2019.py \
  --input-root /path/to/BraTS2019 \
  --output-root data/brats2019_npz
```

Create 20% labeled split with the paper's 250/25/60 train/val/test setting:

```bash
python tools/make_splits.py \
  --data-root data/brats2019_npz \
  --output splits/brats2019_20p.json \
  --train 250 --val 25 --test 60 \
  --labeled-ratio 0.2 \
  --seed 2025
```

For 10% labeled:

```bash
python tools/make_splits.py \
  --data-root data/brats2019_npz \
  --output splits/brats2019_10p.json \
  --train 250 --val 25 --test 60 \
  --labeled-ratio 0.1 \
  --seed 2025
```

### CT / In-House Style Data

The paper resamples all CT scans to `160 x 160 x 120`.

```bash
python tools/preprocess_ct.py \
  --image-dir /path/to/images \
  --label-dir /path/to/labels \
  --output-root data/inhouse_ct_npz \
  --size 160 160 120
```

Create a `7:1:2` split:

```bash
python tools/make_splits.py \
  --data-root data/inhouse_ct_npz \
  --output splits/inhouse_ct_20p.json \
  --train-ratio 0.7 \
  --val-ratio 0.1 \
  --labeled-ratio 0.2 \
  --seed 2025
```

## CLIP Text Embeddings

EFCLIP uses prompts such as:

```text
A medical scan showing a {class}.
```

Precompute text embeddings:

```bash
python tools/precompute_clip_text.py \
  --classes background "brain tumor" \
  --prompt "A medical scan showing a {}." \
  --output data/brats_clip_text.pt
```

Then set the config field:

```yaml
text_embeddings: data/brats_clip_text.pt
```

If `text_embeddings` is empty, the code uses deterministic hashed vectors as an offline fallback. This is useful for debugging only; use CLIP embeddings for paper-faithful experiments.

## Training

BraTS2019, 20% labeled:

```bash
python scripts/train.py --config configs/brats2019_20p.yaml
```

In-house CT, 20% labeled:

```bash
python scripts/train.py --config configs/inhouse_ct_20p.yaml
```

Checkpoints are saved under the `output_dir` specified in the YAML config.

## Evaluation

```bash
python scripts/evaluate.py \
  --config configs/brats2019_20p.yaml \
  --checkpoint checkpoints/brats2019_20p/pavl_final.pth \
  --split test
```

The script reports:

- Dice
- Jaccard
- 95HD

## Inference

```bash
python scripts/infer.py \
  --config configs/brats2019_20p.yaml \
  --checkpoint checkpoints/brats2019_20p/pavl_final.pth \
  --input data/brats2019_npz/case_001.npz \
  --output runs/case_001_pred.npz
```

## Method Mapping

| Paper component | Code |
|---|---|
| V-Net backbone | `pavl/models/vnet.py` |
| URM adapter, excitation, classifier | `URMHead` in `pavl/models/pavl.py` |
| URM loss Eq. 3 | `urm_loss` in `pavl/losses.py` |
| Probability-guided prototype sampling Eq. 4 | `prototype_alignment` in `pavl/losses.py` |
| Gaussian prototype Eq. 5-6 | `prototype_alignment` in `pavl/losses.py` |
| Wasserstein-2 Eq. 7 | `prototype_alignment` in `pavl/losses.py` |
| Rectified pseudo-label consistency Eq. 8 | `consistency_loss` in `pavl/losses.py` |
| EFCLIP Eq. 9-10 | `EFCLIPHead` and `semantic_contrastive_loss` |
| Full loss Eq. 11 | `scripts/train.py` |

## Citation

If you use this reproduction, please cite the original paper:

```bibtex
@inproceedings{kuang2025pavl,
  title={PAVL: Enhancing Feature Prototype Alignment with Vision-Language Model for Semi-Supervised Medical Image Segmentation},
  author={Kuang, Junchang and Chen, Jiale and Feng, Siyang and Liu, Zaiyi and Lin, Huan and Lan, Rushi and Pan, Xipeng},
  booktitle={Proceedings},
  year={2025}
}
```

Please verify the venue/year fields against the final published version before submitting a paper or release.
