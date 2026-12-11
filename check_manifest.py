"""Check an ImageNet manifest against the EAGC paper's balanced protocol."""

import argparse
import csv
import re
import sys
from collections import Counter


def check(path):
    counts = Counter()
    names = set()
    synsets = {}
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"image_name", "class_index", "class"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("required columns: image_name, class_index, class")
        for row in reader:
            name = (row["image_name"] or "").strip()
            synset = (row["class"] or "").strip()
            index = int(row["class_index"] or "-1")
            if not name or name in names:
                raise ValueError(f"line {reader.line_num}: missing or duplicate filename")
            if not 0 <= index < 1000 or not re.fullmatch(r"n[0-9]{8}", synset):
                raise ValueError(f"line {reader.line_num}: invalid class index or synset")
            if synsets.setdefault(index, synset) != synset:
                raise ValueError(f"line {reader.line_num}: inconsistent synset for {index}")
            names.add(name)
            counts[index] += 1
    balanced = sum(counts[i] == 5 for i in range(1000))
    print(f"Images: {len(names)}; classes: {len(counts)}; classes with five images: {balanced}")
    if len(set(synsets.values())) != len(synsets):
        raise ValueError("multiple class indices refer to the same synset")
    if balanced != 1000:
        raise ValueError("expected five images for every class index from 0 to 999")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    try:
        check(parser.parse_args().manifest)
    except (ValueError, OSError, csv.Error) as exc:
        sys.exit(f"Manifest check failed: {exc}")
