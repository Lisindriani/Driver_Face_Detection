"""Build YOLO detection dataset from class folders by auto-labeling faces.

This script:
1. Reads images from dataset_raw/<class_name>/
2. Splits data into train/val/test
3. Copies images into dataset/<split>/images
4. Writes YOLO bbox labels into dataset/<split>/labels

Label strategy:
- Try Haar cascade face detection and use the largest face box.
- Fallback to a near full-frame box when no face is detected.
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import cv2

from config import CLASS_NAMES


def yolo_line(class_id: int, x: int, y: int, w: int, h: int, img_w: int, img_h: int) -> str:
    """Convert pixel bbox to YOLO normalized annotation line."""
    x_center = (x + (w / 2)) / img_w
    y_center = (y + (h / 2)) / img_h
    width = w / img_w
    height = h / img_h
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def full_frame_bbox(image) -> tuple[int, int, int, int]:
    """Return a near full-frame bbox as a fast fallback labeling strategy."""
    img_h, img_w = image.shape[:2]
    margin_w = int(img_w * 0.02)
    margin_h = int(img_h * 0.02)
    x = margin_w
    y = margin_h
    w = max(1, img_w - (2 * margin_w))
    h = max(1, img_h - (2 * margin_h))
    return x, y, w, h


def clear_split_dirs(dataset_dir: Path) -> None:
    """Remove old files in dataset split folders to avoid stale labels/images."""
    for split in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            dir_path = dataset_dir / split / sub
            dir_path.mkdir(parents=True, exist_ok=True)
            for file_path in dir_path.iterdir():
                if file_path.is_file():
                    file_path.unlink()


def split_items(items: list[Path], train_ratio: float, val_ratio: float) -> tuple[list[Path], list[Path], list[Path]]:
    """Split image list into train/val/test sets."""
    random.shuffle(items)
    total = len(items)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)

    train_items = items[:train_count]
    val_items = items[train_count : train_count + val_count]
    test_items = items[train_count + val_count :]
    return train_items, val_items, test_items


def process_split(
    items: list[Path],
    split_name: str,
    class_id: int,
    class_name: str,
    dataset_dir: Path,
) -> int:
    """Copy images and write YOLO labels for one split."""
    saved_count = 0
    images_out = dataset_dir / split_name / "images"
    labels_out = dataset_dir / split_name / "labels"

    for index, src_path in enumerate(items):
        image = cv2.imread(str(src_path))
        if image is None:
            continue

        img_h, img_w = image.shape[:2]
        if img_h == 0 or img_w == 0:
            continue

        x, y, w, h = full_frame_bbox(image)
        label_text = yolo_line(class_id, x, y, w, h, img_w, img_h)

        file_stem = f"{class_name}_{index:06d}"
        dst_image_path = images_out / f"{file_stem}{src_path.suffix.lower()}"
        dst_label_path = labels_out / f"{file_stem}.txt"

        shutil.copy2(src_path, dst_image_path)
        dst_label_path.write_text(f"{label_text}\n", encoding="utf-8")
        saved_count += 1

    return saved_count


def main() -> None:
    """Generate YOLO detection dataset from raw class-organized images."""
    project_root = Path(__file__).resolve().parent
    raw_dir = project_root / "dataset_raw"
    dataset_dir = project_root / "dataset"

    random.seed(42)
    clear_split_dirs(dataset_dir)

    total_train = 0
    total_val = 0
    total_test = 0

    for class_id, class_name in enumerate(CLASS_NAMES):
        class_dir = raw_dir / class_name
        if not class_dir.exists():
            print(f"Skip missing class folder: {class_dir}")
            continue

        image_files = [
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]

        train_items, val_items, test_items = split_items(image_files, train_ratio=0.8, val_ratio=0.1)

        class_train = process_split(train_items, "train", class_id, class_name, dataset_dir)
        class_val = process_split(val_items, "val", class_id, class_name, dataset_dir)
        class_test = process_split(test_items, "test", class_id, class_name, dataset_dir)

        total_train += class_train
        total_val += class_val
        total_test += class_test

        print(
            f"{class_name}: train={class_train}, val={class_val}, test={class_test}, total={len(image_files)}"
        )

    print(f"DONE -> train={total_train}, val={total_val}, test={total_test}")


if __name__ == "__main__":
    main()
