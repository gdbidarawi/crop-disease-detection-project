"""
utils/preprocess.py
-------------------
Image preprocessing utilities shared by training, evaluation, and the API server.
"""

import numpy as np
from PIL import Image, ImageOps
import io


# ── Constants ────────────────────────────────────────────────────────────────

IMAGE_SIZE = (224, 224)          # MobileNetV2 default input size
MEAN = np.array([0.485, 0.456, 0.406])   # ImageNet channel means
STD  = np.array([0.229, 0.224, 0.225])   # ImageNet channel stds


# ── Core helpers ─────────────────────────────────────────────────────────────

def load_image(source) -> Image.Image:
    """
    Load an image from a file path, bytes, or file-like object.
    Always returns an RGB PIL Image.
    """
    if isinstance(source, (str, bytes, bytearray)) and not hasattr(source, "read"):
        if isinstance(source, str):
            img = Image.open(source)
        else:
            img = Image.open(io.BytesIO(source))
    else:
        img = Image.open(source)

    img = ImageOps.exif_transpose(img)   # correct rotation from EXIF
    return img.convert("RGB")


def resize_image(img: Image.Image, size: tuple = IMAGE_SIZE) -> Image.Image:
    """
    Resize image to target size with high-quality Lanczos resampling.
    """
    return img.resize(size, Image.LANCZOS)


def center_crop(img: Image.Image, size: tuple = IMAGE_SIZE) -> Image.Image:
    """
    Center-crop an image to the given size.
    Useful for evaluation (vs random crop for training).
    """
    w, h = img.size
    tw, th = size
    left   = (w - tw) // 2
    top    = (h - th) // 2
    return img.crop((left, top, left + tw, top + th))


def to_array(img: Image.Image) -> np.ndarray:
    """Convert a PIL Image to a float32 numpy array in [0, 1]."""
    return np.array(img, dtype=np.float32) / 255.0


def normalize(arr: np.ndarray) -> np.ndarray:
    """Apply ImageNet mean/std normalization."""
    return (arr - MEAN) / STD


def preprocess_for_model(source, augment: bool = False) -> np.ndarray:
    """
    Full preprocessing pipeline: load → resize → normalize → batch dim.

    Parameters
    ----------
    source  : file path (str), bytes, or file-like object
    augment : if True, apply light random augmentation (for training)

    Returns
    -------
    numpy array of shape (1, 224, 224, 3), normalized
    """
    img = load_image(source)
    img = resize_image(img)

    if augment:
        img = _random_flip(img)
        img = _random_brightness(img)

    arr = to_array(img)
    arr = normalize(arr)
    return np.expand_dims(arr, axis=0)   # add batch dimension


def preprocess_batch(sources, augment: bool = False) -> np.ndarray:
    """
    Preprocess a list of sources into a single batched array.
    """
    arrays = [preprocess_for_model(s, augment=augment)[0] for s in sources]
    return np.stack(arrays, axis=0)


# ── Private augmentation helpers ─────────────────────────────────────────────

def _random_flip(img: Image.Image) -> Image.Image:
    """Randomly flip the image horizontally."""
    if np.random.rand() > 0.5:
        return ImageOps.mirror(img)
    return img


def _random_brightness(img: Image.Image, delta: float = 0.2) -> Image.Image:
    """Randomly adjust brightness."""
    from PIL import ImageEnhance
    factor = 1.0 + np.random.uniform(-delta, delta)
    enhancer = ImageEnhance.Brightness(img)
    return enhancer.enhance(factor)


# ── Keras data generator helper ───────────────────────────────────────────────

def build_data_generators(train_dir: str, val_dir: str, batch_size: int = 32):
    """
    Build Keras ImageDataGenerators for training and validation.

    Returns (train_gen, val_gen, class_names)
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
    )

    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    # Invert class_indices → {index: class_name}
    class_names = {v: k for k, v in train_gen.class_indices.items()}

    return train_gen, val_gen, class_names
