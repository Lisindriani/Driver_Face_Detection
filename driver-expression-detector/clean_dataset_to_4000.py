"""Clean dataset_raw by keeping top-quality images per class.

This script keeps a fixed number of images per class and moves the rest
to dataset_raw_removed for traceability.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import shutil

import cv2
import numpy as np


KEEP_PER_CLASS = 4000
SOURCE_DIR = Path("dataset_raw")
REMOVED_DIR = Path("dataset_raw_removed")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class ImageScore:
    path: Path
    score: float


def list_images(class_dir: Path) -> list[Path]:
    return [
        p
        for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]


def safe_imread(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def exposure_score(gray: np.ndarray) -> float:
    mean = float(gray.mean())
    # Prefer images with mid exposure around 128.
    return max(0.0, 1.0 - abs(mean - 128.0) / 128.0)


def entropy_score(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    p = hist / (hist.sum() + 1e-9)
    entropy = -float(np.sum(p * np.log2(p + 1e-12)))
    return min(1.0, entropy / 8.0)


def blur_score(gray: np.ndarray) -> float:
    var_lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Saturating curve: quickly rewards sharp images, avoids huge outliers.
    return 1.0 - math.exp(-var_lap / 150.0)


def resolution_score(img: np.ndarray) -> float:
    h, w = img.shape[:2]
    megapixels = (w * h) / 1_000_000.0
    return min(1.0, megapixels / 0.5)


def quality_score(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    b = blur_score(gray)
    e = exposure_score(gray)
    t = entropy_score(gray)
    r = resolution_score(img)

    # Weighted combination tuned for face-expression stills.
    return 0.45 * b + 0.25 * e + 0.20 * t + 0.10 * r


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clean_class(class_dir: Path, removed_root: Path, keep_n: int) -> tuple[int, int, int]:
    images = list_images(class_dir)
    total = len(images)

    if total <= keep_n:
        return total, total, 0

    scored: list[ImageScore] = []
    unreadable: list[Path] = []

    for path in images:
        img = safe_imread(path)
        if img is None:
            unreadable.append(path)
            continue
        scored.append(ImageScore(path=path, score=quality_score(img)))

    # Treat unreadable images as lowest quality by appending with very low score.
    for path in unreadable:
        scored.append(ImageScore(path=path, score=-1.0))

    scored.sort(key=lambda x: x.score, reverse=True)

    keep_set = {x.path for x in scored[:keep_n]}
    to_remove = [x.path for x in scored[keep_n:]]

    removed_class_dir = removed_root / class_dir.name
    ensure_dir(removed_class_dir)

    moved = 0
    for src in to_remove:
        dst = removed_class_dir / src.name
        if dst.exists():
            stem = src.stem
            suffix = src.suffix
            i = 1
            while True:
                candidate = removed_class_dir / f"{stem}_{i}{suffix}"
                if not candidate.exists():
                    dst = candidate
                    break
                i += 1
        shutil.move(str(src), str(dst))
        moved += 1

    return total, len(keep_set), moved


def main() -> None:
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Source dataset not found: {SOURCE_DIR.resolve()}")

    ensure_dir(REMOVED_DIR)

    class_dirs = sorted([d for d in SOURCE_DIR.iterdir() if d.is_dir()])
    if not class_dirs:
        raise RuntimeError("No class folders found in dataset_raw")

    print(f"Cleaning classes in: {SOURCE_DIR.resolve()}")
    print(f"Removed files will be moved to: {REMOVED_DIR.resolve()}")
    print(f"Target per class: {KEEP_PER_CLASS}\n")

    for class_dir in class_dirs:
        before, kept, moved = clean_class(class_dir, REMOVED_DIR, KEEP_PER_CLASS)
        print(f"{class_dir.name}: before={before}, kept={kept}, moved={moved}")

    print("\nDone.")


if __name__ == "__main__":
    main()
