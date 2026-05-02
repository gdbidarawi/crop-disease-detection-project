"""
utils/augment.py
----------------
Offline and on-the-fly data augmentation utilities.
Use offline augmentation to expand a small dataset before training.
"""

import os
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from pathlib import Path
from tqdm import tqdm


# ── Individual augmentation transforms ───────────────────────────────────────

def random_horizontal_flip(img: Image.Image, p: float = 0.5) -> Image.Image:
    return ImageOps.mirror(img) if np.random.rand() < p else img


def random_vertical_flip(img: Image.Image, p: float = 0.3) -> Image.Image:
    return ImageOps.flip(img) if np.random.rand() < p else img


def random_rotation(img: Image.Image, max_degrees: float = 30) -> Image.Image:
    angle = np.random.uniform(-max_degrees, max_degrees)
    return img.rotate(angle, expand=False, fillcolor=(0, 0, 0))


def random_brightness(img: Image.Image, low: float = 0.7, high: float = 1.3) -> Image.Image:
    factor = np.random.uniform(low, high)
    return ImageEnhance.Brightness(img).enhance(factor)


def random_contrast(img: Image.Image, low: float = 0.8, high: float = 1.2) -> Image.Image:
    factor = np.random.uniform(low, high)
    return ImageEnhance.Contrast(img).enhance(factor)


def random_saturation(img: Image.Image, low: float = 0.8, high: float = 1.2) -> Image.Image:
    factor = np.random.uniform(low, high)
    return ImageEnhance.Color(img).enhance(factor)


def random_sharpness(img: Image.Image, low: float = 0.5, high: float = 2.0) -> Image.Image:
    factor = np.random.uniform(low, high)
    return ImageEnhance.Sharpness(img).enhance(factor)


def random_blur(img: Image.Image, p: float = 0.2, radius: float = 1.5) -> Image.Image:
    if np.random.rand() < p:
        return img.filter(ImageFilter.GaussianBlur(radius=radius))
    return img


def random_crop_and_resize(
    img: Image.Image,
    size: tuple = (224, 224),
    min_crop_ratio: float = 0.7,
) -> Image.Image:
    """Randomly crop a portion of the image and resize back to target size."""
    w, h = img.size
    crop_ratio = np.random.uniform(min_crop_ratio, 1.0)
    new_w = int(w * crop_ratio)
    new_h = int(h * crop_ratio)
    left  = np.random.randint(0, w - new_w + 1)
    top   = np.random.randint(0, h - new_h + 1)
    img   = img.crop((left, top, left + new_w, top + new_h))
    return img.resize(size, Image.LANCZOS)


def add_gaussian_noise(img: Image.Image, std: float = 10.0) -> Image.Image:
    """Add Gaussian noise to mimic sensor noise or image compression artefacts."""
    arr   = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, std, arr.shape)
    arr   = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def cutout(img: Image.Image, n_holes: int = 1, hole_size: int = 40) -> Image.Image:
    """
    Randomly mask out square regions of the image (Cutout regularisation).
    Helps the model learn from partial views — useful for occluded leaves.
    """
    arr  = np.array(img)
    h, w = arr.shape[:2]
    for _ in range(n_holes):
        y  = np.random.randint(0, h)
        x  = np.random.randint(0, w)
        y1 = max(0, y - hole_size // 2)
        y2 = min(h, y + hole_size // 2)
        x1 = max(0, x - hole_size // 2)
        x2 = min(w, x + hole_size // 2)
        arr[y1:y2, x1:x2] = 0
    return Image.fromarray(arr)


# ── Composed pipeline ─────────────────────────────────────────────────────────

def augment_image(img: Image.Image, strong: bool = False) -> Image.Image:
    """
    Apply a random sequence of augmentations to a single image.

    Parameters
    ----------
    img    : PIL Image (RGB)
    strong : if True, apply heavier augmentations (noise, cutout, larger crops)
    """
    img = random_horizontal_flip(img)
    img = random_vertical_flip(img)
    img = random_rotation(img, max_degrees=25 if not strong else 45)
    img = random_brightness(img)
    img = random_contrast(img)
    img = random_saturation(img)
    img = random_sharpness(img)
    img = random_blur(img, p=0.15)
    img = random_crop_and_resize(img, min_crop_ratio=0.75 if not strong else 0.6)

    if strong:
        img = add_gaussian_noise(img, std=8.0)
        img = cutout(img, n_holes=2, hole_size=30)

    return img


# ── Offline augmentation (expand dataset on disk) ─────────────────────────────

def offline_augment_directory(
    src_dir: str,
    dst_dir: str,
    augmentations_per_image: int = 5,
    strong: bool = False,
):
    """
    Walk src_dir (class subfolders → images), augment each image N times,
    and write results to dst_dir maintaining the same folder structure.

    Parameters
    ----------
    src_dir                 : path to the original dataset split (e.g. dataset/train)
    dst_dir                 : output path for augmented images
    augmentations_per_image : how many augmented copies to create per source image
    strong                  : use heavier augmentation pipeline
    """
    src_path = Path(src_dir)
    dst_path = Path(dst_dir)
    dst_path.mkdir(parents=True, exist_ok=True)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    all_images = [
        p for p in src_path.rglob("*")
        if p.suffix.lower() in image_extensions
    ]

    print(f"Found {len(all_images)} source images in '{src_dir}'")
    print(f"Generating {augmentations_per_image} augmentations each → "
          f"{len(all_images) * augmentations_per_image} new images")

    for img_path in tqdm(all_images, desc="Augmenting"):
        relative  = img_path.relative_to(src_path)
        class_dir = dst_path / relative.parent
        class_dir.mkdir(parents=True, exist_ok=True)

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"  [skip] {img_path}: {e}")
            continue

        # Copy original
        img.save(class_dir / img_path.name)

        # Write augmented copies
        stem = img_path.stem
        ext  = img_path.suffix
        for i in range(augmentations_per_image):
            aug_img  = augment_image(img, strong=strong)
            out_name = f"{stem}_aug{i:03d}{ext}"
            aug_img.save(class_dir / out_name)

    print("Done.")


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Offline dataset augmentation")
    parser.add_argument("--src", required=True, help="Source dataset directory")
    parser.add_argument("--dst", required=True, help="Output directory")
    parser.add_argument("--n",   type=int, default=5,
                        help="Augmented copies per image (default: 5)")
    parser.add_argument("--strong", action="store_true",
                        help="Use heavier augmentation pipeline")
    args = parser.parse_args()

    offline_augment_directory(args.src, args.dst, args.n, args.strong)
