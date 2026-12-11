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

## ImageNet evaluation subsets

**ResNet-50 and VGG-19-BN.** We follow *Rethinking the Backward Propagation for Adversarial Transferability* (NeurIPS 2023, [BPA](https://github.com/Trustworthy-AI-Group/BPA/tree/5b796775c318c5e3457805d455de264220e97938)) and reuse its published [ResNet-50 CSV](https://github.com/Trustworthy-AI-Group/BPA/blob/5b796775c318c5e3457805d455de264220e97938/data/imagenet/selected_imagenet_resnet50.csv) and [VGG-19-BN CSV](https://github.com/Trustworthy-AI-Group/BPA/blob/5b796775c318c5e3457805d455de264220e97938/data/imagenet/selected_imagenet_vgg19_bn.csv). Each lists 5,000 distinct ImageNet validation images. These subsets are not class-balanced: the manifests contain 978 and 968 distinct class labels, respectively.

**ViT-B/16 (Table 4).** We selected a separate subset using the `timm/vit_base_patch16_224.augreg2_in21k_ft_in1k` source classifier. In sorted ImageNet validation filename order, we retained the first five correctly classified images from each of the 1,000 classes. The [ViT-B/16 CSV](data/imagenet/selected_imagenet_vit_base_patch16_224.csv) lists all 5,000 images, their ground-truth labels, saved source predictions, and validation positions. The five-per-class criterion applies to this ViT subset, not to the two BPA manifests. No ImageNet images are redistributed.

## Release contents

This checkout currently contains documentation, the ViT manifest, and a standard-library manifest checker. It does not include model weights or a validated end-to-end implementation.

To check the class balance and filename uniqueness of the ViT subset:

```sh
python3 check_manifest.py data/imagenet/selected_imagenet_vit_base_patch16_224.csv
```

The expected columns are `image_name`, `class_index` (0–999), and `class` (ImageNet synset). The check requires 5,000 distinct filenames, one synset per class index and vice versa, and five examples for each of the 1,000 indices. A passing check confirms the manifest structure, not image contents, model predictions, or the identity of a historical run.
