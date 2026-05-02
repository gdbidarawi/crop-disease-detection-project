"""
train.py
--------
Main training script for the crop disease classifier.

Usage:
    python train.py
    python train.py --epochs 30 --batch_size 16 --lr 0.0001
"""

import os
import json
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    TensorBoard,
)
from utils.preprocess import build_data_generators
from utils.evaluate   import plot_training_history

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ── Paths ─────────────────────────────────────────────────────────────────────
TRAIN_DIR = "dataset/train"
VAL_DIR   = "dataset/val"
MODEL_DIR = "model"
MODEL_H5  = os.path.join(MODEL_DIR, "model.h5")
LABELS_JSON = os.path.join(MODEL_DIR, "labels.json")


# ── Model builder ─────────────────────────────────────────────────────────────

def build_model(num_classes: int, learning_rate: float = 1e-4):
    """
    MobileNetV2 backbone with a custom classification head.
    First phase: train only the head (backbone frozen).
    Call unfreeze_top_layers() + recompile for fine-tuning phase 2.
    """
    base = keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False   # freeze backbone initially

    inputs  = keras.Input(shape=(224, 224, 3))
    x       = base(inputs, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.Dense(512, activation="relu")(x)
    x       = layers.Dropout(0.4)(x)
    x       = layers.Dense(256, activation="relu")(x)
    x       = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="crop_disease_classifier")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")],
    )
    return model, base


def unfreeze_top_layers(model, base_model, num_layers: int = 30, lr: float = 1e-5):
    """Unfreeze the top N layers of the backbone for fine-tuning."""
    base_model.trainable = True
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")],
    )
    print(f"Fine-tuning: top {num_layers} backbone layers unfrozen (lr={lr})")
    return model


# ── Callbacks ─────────────────────────────────────────────────────────────────

def build_callbacks(phase: int = 1):
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    return [
        ModelCheckpoint(
            filepath=MODEL_H5,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=8 if phase == 1 else 5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        TensorBoard(log_dir=f"logs/phase{phase}", histogram_freq=0),
    ]


# ── Training entry point ──────────────────────────────────────────────────────

def train(
    epochs_phase1: int = 20,
    epochs_phase2: int = 15,
    batch_size:    int = 32,
    learning_rate: float = 1e-4,
):
    # ── 1. Data generators ────────────────────────────────────────────────────
    print("Building data generators …")
    train_gen, val_gen, class_names = build_data_generators(
        TRAIN_DIR, VAL_DIR, batch_size=batch_size
    )
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {list(class_names.values())}")

    # Save labels map
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(LABELS_JSON, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"Labels saved to {LABELS_JSON}")

    # ── 2. Build model ────────────────────────────────────────────────────────
    model, base_model = build_model(num_classes, learning_rate=learning_rate)
    model.summary()

    # ── 3. Phase 1: train head only ───────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  PHASE 1 — Training classification head ({epochs_phase1} epochs)")
    print(f"{'='*60}\n")

    history1 = model.fit(
        train_gen,
        epochs=epochs_phase1,
        validation_data=val_gen,
        callbacks=build_callbacks(phase=1),
    )

    # ── 4. Phase 2: fine-tune top backbone layers ─────────────────────────────
    print(f"\n{'='*60}")
    print(f"  PHASE 2 — Fine-tuning backbone ({epochs_phase2} epochs)")
    print(f"{'='*60}\n")

    model = unfreeze_top_layers(model, base_model, num_layers=30, lr=1e-5)

    history2 = model.fit(
        train_gen,
        epochs=epochs_phase2,
        validation_data=val_gen,
        callbacks=build_callbacks(phase=2),
    )

    # ── 5. Combine histories and plot ─────────────────────────────────────────
    combined = {}
    for key in ["accuracy", "val_accuracy", "loss", "val_loss"]:
        combined[key] = history1.history[key] + history2.history[key]

    plot_training_history(combined, save_path="model/training_history.png")

    # ── 6. Final save ─────────────────────────────────────────────────────────
    model.save(MODEL_H5)
    print(f"\nFinal model saved to {MODEL_H5}")

    val_loss, val_acc, *_ = model.evaluate(val_gen, verbose=0)
    print(f"Best val accuracy: {val_acc:.4f}")

    return model


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train crop disease classifier")
    parser.add_argument("--epochs1",     type=int,   default=20,   help="Phase-1 epochs (head only)")
    parser.add_argument("--epochs2",     type=int,   default=15,   help="Phase-2 epochs (fine-tune)")
    parser.add_argument("--batch_size",  type=int,   default=32)
    parser.add_argument("--lr",          type=float, default=1e-4, help="Initial learning rate")
    args = parser.parse_args()

    train(
        epochs_phase1=args.epochs1,
        epochs_phase2=args.epochs2,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
