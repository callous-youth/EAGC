# EAGC

**Transferable Adversarial Attacks via Evidence-Augmented Gradient Construction**  
AAAI 2027 · Yaohua Liu, Yifan Guo, Jiaxin Gao, Zhu Liu, and Risheng Liu

EAGC studies how the gradient at each step is constructed. RCGA combines evidence from competing class boundaries and classifier probes. DCST measures how a frozen DINOv2 observer responds to a short step in that direction. CREC combines the auxiliary signals with the original classification gradient.

## Results reported in the paper

| Comparison | Baseline ASR (%) | With EAGC (%) |
| --- | ---: | ---: |
| ResNet-50 surrogate, mean over 16 configurations and 13 victims | 39.44 | 44.83 |
| ViT-B/16 surrogate, PGD, 12 other victims | 38.32 | 40.74 |
| ResNet-50 surrogate, runtime-matched PGD comparison | 37.85 | 42.47 |

These are results reported in the paper, not numbers reproduced by this checkout. Untargeted ASR is measured over the selected images, without first excluding clean victim errors.

## Release contents

This checkout currently contains documentation and a standard-library tool for auditing dataset manifests. It does not include model weights, ImageNet images, or a validated end-to-end implementation.

To check a candidate manifest against the class-balanced protocol:

```sh
python3 check_manifest.py path/to/manifest.csv
```

The expected columns are `image_name`, `class_index` (0–999), and `class` (ImageNet synset). The check requires 5,000 distinct filenames, one synset per class index and vice versa, and five examples for each of the 1,000 indices. A passing check confirms the manifest structure, not image contents, model predictions, or the identity of a historical run.
