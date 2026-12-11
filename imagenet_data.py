"""Load the paper's ImageNet validation subsets in manifest order."""

import csv
from pathlib import Path

from PIL import Image


class SelectedImagenet:
    def __init__(self, imagenet_val_dir, selected_images_csv, transform=None):
        self.root = Path(imagenet_val_dir)
        self.transform = transform
        with open(selected_images_csv, newline="", encoding="utf-8-sig") as stream:
            rows = csv.DictReader(stream)
            self.samples = [(row["class"], row["image_name"], int(row["class_index"]))
                            for row in rows]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        synset, filename, label = self.samples[index]
        with Image.open(self.root / synset / filename) as source:
            image = source.convert("RGB")
        return (self.transform(image) if self.transform is not None else image), label
