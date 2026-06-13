import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rebuild dataset_index.csv, splits.csv, stats.json using folder names as labels (keeps 'sanitation')")
    p.add_argument("--images-root", type=Path, required=True, help="Root folder with class subfolders containing images")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory to write dataset_index.csv, splits.csv, stats.json")
    p.add_argument("--train", type=float, default=0.7)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def is_image(path: Path) -> bool:
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    args = parse_args()
    if abs((args.train + args.val + args.test) - 1.0) > 1e-6:
        raise ValueError("train+val+test must equal 1.0")

    rng = random.Random(args.seed)
    images_root: Path = args.images_root
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect rows (filepath absolute, label from folder name)
    rows: List[Tuple[str, str]] = []
    by_label: Dict[str, List[str]] = {}

    if not images_root.is_dir():
        raise FileNotFoundError(f"images-root not found: {images_root}")

    for cls_dir in sorted([p for p in images_root.iterdir() if p.is_dir()]):
        label = cls_dir.name  # keep as-is, e.g., 'sanitation'
        files = []
        for img_path in cls_dir.rglob("*"):
            if img_path.is_file() and is_image(img_path):
                files.append(str(img_path.resolve()))
        if not files:
            continue
        rows.extend([(fp, label) for fp in files])
        by_label[label] = files

    # Shuffle per label for stratified split
    for lbl in by_label:
        rng.shuffle(by_label[lbl])

    # Write dataset_index.csv
    dataset_index_path = out_dir / "dataset_index.csv"
    with dataset_index_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "label"])  # header
        for fp, lbl in rows:
            w.writerow([fp, lbl])

    # Build splits.csv
    splits_path = out_dir / "splits.csv"
    with splits_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "label", "split"])  # header
        split_counts = {"train": 0, "val": 0, "test": 0}
        label_counts: Dict[str, int] = {}
        for lbl, filepaths in sorted(by_label.items()):
            n = len(filepaths)
            n_train = int(round(n * args.train))
            n_val = int(round(n * args.val))
            n_test = max(n - n_train - n_val, 0)
            if n_train + n_val + n_test != n:
                n_test = n - n_train - n_val

            train_files = filepaths[:n_train]
            val_files = filepaths[n_train:n_train + n_val]
            test_files = filepaths[n_train + n_val:]

            for fp in train_files:
                w.writerow([fp, lbl, "train"])
            for fp in val_files:
                w.writerow([fp, lbl, "val"])
            for fp in test_files:
                w.writerow([fp, lbl, "test"])

            split_counts["train"] += len(train_files)
            split_counts["val"] += len(val_files)
            split_counts["test"] += len(test_files)
            label_counts[lbl] = n

    # Stats
    stats = {
        "created": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "images_root": str(images_root.resolve()),
        "total_images": sum(label_counts.values()),
        "label_counts": label_counts,
        "split_counts": split_counts,
        "ratios": {"train": args.train, "val": args.val, "test": args.test},
        "note": "Labels are taken from folder names; 'sanitation' kept as-is.",
    }
    with (out_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Wrote: {dataset_index_path}")
    print(f"Wrote: {splits_path}")
    print(f"Wrote: {out_dir / 'stats.json'}")


if __name__ == "__main__":
    main()
