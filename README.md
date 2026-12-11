# Transferable Adversarial Attacks via Evidence-Augmented Gradient Construction

[![Conference](https://img.shields.io/badge/AAAI-2027-1f4e79.svg)](https://aaai.org/)
[![Python](https://img.shields.io/badge/Python-3.10-3776ab.svg)](environment-eval.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-ee4c2c.svg)](environment-eval.yml)

**Yaohua Liu**<sup>1</sup>, **Yifan Guo**<sup>2</sup>, **Jiaxin Gao**<sup>3,*</sup>, **Zhu Liu**<sup>2</sup>, **Risheng Liu**<sup>2</sup>  
<sup>1</sup>The University of Hong Kong &nbsp;·&nbsp; <sup>2</sup>Dalian University of Technology &nbsp;·&nbsp; <sup>3</sup>The Hong Kong Polytechnic University  
<sup>*</sup>Corresponding author

Official repository for the AAAI 2027 paper *"Transferable Adversarial Attacks via Evidence-Augmented Gradient Construction (EAGC)"*.

---

## Overview

Most transferable adversarial attacks modify *where* gradients are evaluated (input transformations, weight perturbations), *how* trajectories are aggregated over time (momentum, variance tuning), or *which* surrogate models supply supervision, while leaving the single-step cross-entropy (CE) gradient itself intact. In practice, the instantaneous CE gradient conflates competing class boundaries and inherits surrogate-specific representation biases that generalize poorly to unseen architectures.

**EAGC** is a training-free, plug-compatible framework that reconstructs each per-step attack gradient before passing it to the underlying optimizer:

1. **Rival Consensus Gradient Augmentation (RCGA)** decomposes local boundary competition over the top-$K$ incorrect classes, filters out outlier class directions via centroid cosine consensus, and pairs boundary evidence with scale-aligned classifier probes.
2. **Direction-Conditioned Semantic Transport (DCST)** takes a short look-ahead step along the RCGA proposal through a frozen self-supervised **DINOv2** (`ViT-S/14`) observer, extracting detached patch-token displacement and mapping local semantic agreement back to input space.
3. **Conflict-Restricted Evidence Composition (CREC)** anchors auxiliary boundary and semantic directions asymmetrically to the primary CE objective, projecting out conflicting components while preserving the projection, momentum, transformation, and companion rules of the base attack.

---

## Repository Structure

```text
EAGC/
├── data/imagenet/
│   └── selected_imagenet_vit_base_patch16_224.csv   # 5,000-image balanced manifest for ViT-B/16 (5/class)
├── defense/
│   └── JPEG.py                                      # JPEG compression defense (quality = 75)
├── imagenet_data.py                                 # Deterministic ImageNet subset loader (SelectedImagenet)
├── check_manifest.py                                # Integrity & class-balance verifier for CSV manifests
├── evaluate_predictions.py                          # Top-1 prediction scorer for untargeted ASR
└── environment-eval.yml                             # Conda environment specification
```

> **Release Status:** Evaluation utilities, defense preprocessing, and the ViT-B/16 evaluation manifest are provided in this release. Core EAGC gradient construction and full attack generation scripts are being cleaned up and will be added to this repository.

---

## Evaluation Subsets & Data Preparation

No ImageNet images are redistributed in this repository. Point the loader to a standard ImageNet-1K validation directory organized by synset folder:

```text
/path/to/imagenet/val/
├── n01440764/
│   ├── ILSVRC2012_val_00000293.JPEG
│   └── ...
└── ...
```

All manifests share the three-column CSV schema `class_index,class,image_name` (`0–999` zero-based label, WordNet synset ID, and validation filename):

- **ResNet-50 and VGG-19-BN (5,000 images each):** Following [BPA](https://github.com/Trustworthy-AI-Group/BPA/tree/5b796775c318c5e3457805d455de264220e97938) (*Wang, Tong, and He, NeurIPS 2023*), we use the official surrogate-correct subsets [`selected_imagenet_resnet50.csv`](https://github.com/Trustworthy-AI-Group/BPA/blob/5b796775c318c5e3457805d455de264220e97938/data/imagenet/selected_imagenet_resnet50.csv) and [`selected_imagenet_vgg19_bn.csv`](https://github.com/Trustworthy-AI-Group/BPA/blob/5b796775c318c5e3457805d455de264220e97938/data/imagenet/selected_imagenet_vgg19_bn.csv) directly.
- **ViT-B/16 (5,000 images, 5 per class):** Provided in [`data/imagenet/selected_imagenet_vit_base_patch16_224.csv`](data/imagenet/selected_imagenet_vit_base_patch16_224.csv). Using `timm/vit_base_patch16_224.augreg2_in21k_ft_in1k` as the source classifier, we retain the first five correctly classified validation images per class in sorted filename order.

To verify the uniqueness, synset bijection, and `5 × 1,000` class balance of the ViT-B/16 manifest (standard library only):

```bash
python3 check_manifest.py data/imagenet/selected_imagenet_vit_base_patch16_224.csv
```

---

## Environment & Usage

### 1. Setup

```bash
conda env create -f environment-eval.yml
conda activate eagc-eval
```

### 2. Deterministic Subset Loading & JPEG Defense

`SelectedImagenet` preserves exact manifest row ordering so paired baseline and EAGC runs process identical batches:

```python
from torch.utils.data import DataLoader
from imagenet_data import SelectedImagenet
from defense.JPEG import jpeg_compression

dataset = SelectedImagenet(
    imagenet_val_dir="/path/to/imagenet/val",
    selected_images_csv="data/imagenet/selected_imagenet_vit_base_patch16_224.csv",
    transform=preprocess_fn,  # e.g., Resize(256) -> CenterCrop(224) -> ToTensor()
)
loader = DataLoader(dataset, batch_size=25, shuffle=False)

# Optional JPEG compression defense on NCHW tensors in [0, 1] (quality = 75)
x_defended = jpeg_compression(x_adv)
```

### 3. Scoring Saved Predictions

Given a CSV of top-1 victim predictions with header `image_name,prediction` (`0–999` class indices) covering every manifest entry, compute untargeted ASR (fraction misclassified over the full 5,000-image manifest) directly:

```bash
python3 evaluate_predictions.py \
    data/imagenet/selected_imagenet_vit_base_patch16_224.csv \
    predictions.csv
```

---

## Citation

If you find EAGC or our evaluation manifests useful in your research, please consider citing:

```bibtex
@inproceedings{liu2027eagc,
  title={Transferable Adversarial Attacks via Evidence-Augmented Gradient Construction},
  author={Liu, Yaohua and Guo, Yifan and Gao, Jiaxin and Liu, Zhu and Liu, Risheng},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

---

## Acknowledgments

Our implementation builds upon baseline attack frameworks from [TransferAttack](https://github.com/Trustworthy-AI-Group/TransferAttack) and uses the public CNN validation manifests from [BPA](https://github.com/Trustworthy-AI-Group/BPA). We thank the authors for making their code and evaluation protocols publicly available.
