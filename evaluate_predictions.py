"""Compute untargeted ASR from one classifier's saved top-1 predictions."""

import argparse
import csv


def read_labels(path, column):
    result = {}
    with open(path, newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name, label = row["image_name"], int(row[column])
            if not name or name in result or not 0 <= label < 1000:
                raise ValueError(f"Invalid or duplicate entry: {name!r}, {label}")
            result[name] = label
    if not result:
        raise ValueError(f"Empty file: {path}")
    return result


def evaluate(manifest, predictions):
    truth = read_labels(manifest, "class_index")
    pred = read_labels(predictions, "prediction")
    if truth.keys() != pred.keys():
        raise ValueError("Prediction filenames must match the manifest exactly.")
    errors = sum(label != pred[name] for name, label in truth.items())
    return errors, len(truth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("predictions")
    args = parser.parse_args()
    errors, total = evaluate(args.manifest, args.predictions)
    print(f"Untargeted ASR: {100 * errors / total:.2f}% ({errors}/{total})")
