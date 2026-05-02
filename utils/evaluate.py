"""
utils/evaluate.py
-----------------
Model evaluation: classification report, confusion matrix, and per-class accuracy.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    top_k_accuracy_score,
)


# ── Core evaluation function ──────────────────────────────────────────────────

def evaluate_model(model, test_generator, class_names: dict):
    """
    Run full evaluation on a test generator.

    Parameters
    ----------
    model         : loaded Keras model
    test_generator: Keras DirectoryIterator (shuffle=False)
    class_names   : dict {index: class_name}

    Returns
    -------
    dict with accuracy, top5_accuracy, report string, confusion matrix array
    """
    print("Running inference on test set …")
    steps = int(np.ceil(test_generator.samples / test_generator.batch_size))
    y_prob = model.predict(test_generator, steps=steps, verbose=1)

    y_pred = np.argmax(y_prob, axis=1)
    y_true = test_generator.classes[: len(y_pred)]

    labels     = [class_names[i] for i in sorted(class_names)]
    acc        = accuracy_score(y_true, y_pred)

    try:
        top5 = top_k_accuracy_score(y_true, y_prob, k=min(5, len(class_names)))
    except Exception:
        top5 = None

    report = classification_report(y_true, y_pred, target_names=labels, digits=4)
    cm     = confusion_matrix(y_true, y_pred)

    return {
        "accuracy":      acc,
        "top5_accuracy": top5,
        "report":        report,
        "confusion_matrix": cm,
        "y_true":        y_true,
        "y_pred":        y_pred,
        "y_prob":        y_prob,
        "class_names":   labels,
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_confusion_matrix(cm: np.ndarray, class_names: list, save_path: str = None):
    """
    Plot a normalised confusion matrix heatmap.
    """
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    n = len(class_names)
    fig_size = max(8, n)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    ax.set_title("Normalised Confusion Matrix", fontsize=14, pad=16)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_training_history(history, save_path: str = None):
    """
    Plot training & validation accuracy and loss curves.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["accuracy"]) + 1)

    # Accuracy
    ax1.plot(epochs, history["accuracy"],     label="Train acc",  color="#2196F3")
    ax1.plot(epochs, history["val_accuracy"], label="Val acc",    color="#FF9800", linestyle="--")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Loss
    ax2.plot(epochs, history["loss"],     label="Train loss", color="#4CAF50")
    ax2.plot(epochs, history["val_loss"], label="Val loss",   color="#F44336", linestyle="--")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.suptitle("Training History", fontsize=14, y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training history saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_per_class_accuracy(y_true, y_pred, class_names: list, save_path: str = None):
    """
    Bar chart of per-class accuracy.
    """
    cm  = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    sorted_pairs = sorted(
        zip(class_names, per_class_acc), key=lambda x: x[1], reverse=True
    )
    names, accs = zip(*sorted_pairs)

    colors = ["#4CAF50" if a >= 0.8 else "#FF9800" if a >= 0.6 else "#F44336" for a in accs]

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.7), 5))
    bars = ax.bar(names, accs, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Per-class Accuracy")
    ax.axhline(y=0.8, color="gray", linestyle="--", alpha=0.5, label="80% threshold")
    ax.legend()
    plt.xticks(rotation=45, ha="right")

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{acc:.2%}",
            ha="center", va="bottom", fontsize=8,
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Per-class accuracy plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


# ── Convenience all-in-one runner ─────────────────────────────────────────────

def run_full_evaluation(
    model_path:   str = "model/model.h5",
    labels_path:  str = "model/labels.json",
    test_dir:     str = "dataset/test",
    output_dir:   str = "evaluation_results",
    batch_size:   int = 32,
):
    """
    Load model and test set, run evaluation, save all plots and report.
    """
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    os.makedirs(output_dir, exist_ok=True)

    # Load model & class names
    print(f"Loading model from {model_path} …")
    model = tf.keras.models.load_model(model_path)

    with open(labels_path) as f:
        class_names = {int(k): v for k, v in json.load(f).items()}

    # Build test generator
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)
    test_gen = test_datagen.flow_from_directory(
        test_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    results = evaluate_model(model, test_gen, class_names)

    # Print summary
    print(f"\n{'='*60}")
    print(f"  Overall Accuracy : {results['accuracy']:.4f}")
    if results["top5_accuracy"]:
        print(f"  Top-5 Accuracy   : {results['top5_accuracy']:.4f}")
    print(f"{'='*60}\n")
    print(results["report"])

    # Save report
    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Overall Accuracy: {results['accuracy']:.4f}\n\n")
        f.write(results["report"])
    print(f"Report saved to {report_path}")

    # Save plots
    plot_confusion_matrix(
        results["confusion_matrix"],
        results["class_names"],
        save_path=os.path.join(output_dir, "confusion_matrix.png"),
    )
    plot_per_class_accuracy(
        results["y_true"],
        results["y_pred"],
        results["class_names"],
        save_path=os.path.join(output_dir, "per_class_accuracy.png"),
    )

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_full_evaluation()
