"""Training entrypoint for Speech Emotion Recognition.

Features:
- Dataset auto-load from folders/ZIP files
- MFCC (+ optional acoustic feature) extraction
- Data augmentation
- Train/val/test split: 70/15/15
- Model comparison: CNN, RNN, LSTM, Hybrid CNN+LSTM
- Evaluation metrics and plots
- Model/artifact persistence
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize
from tensorflow.keras.models import load_model

from model import get_callbacks, get_model
from preprocess import PreprocessConfig, prepare_datasets


MODEL_CHOICES = ["cnn", "rnn", "lstm", "hybrid", "all"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Speech Emotion Recognition models")

    parser.add_argument("--dataset_dir", type=str, default="datasets", help="Dataset root directory")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Output directory for artifacts")
    parser.add_argument("--model", type=str, default="all", choices=MODEL_CHOICES, help="Model type")
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--sample_rate", type=int, default=22050, help="Target sample rate")
    parser.add_argument("--duration", type=float, default=3.0, help="Audio duration in seconds")
    parser.add_argument("--max_files", type=int, default=None, help="Optional cap for quick experiments")
    parser.add_argument(
        "--no_augmentation",
        action="store_true",
        help="Disable data augmentation",
    )

    return parser.parse_args()


def plot_emotion_distribution(indices: np.ndarray, class_names: List[str], save_path: Path) -> None:
    counts = np.bincount(indices, minlength=len(class_names))

    plt.figure(figsize=(10, 5))
    sns.barplot(x=class_names, y=counts)
    plt.title("Emotion Distribution")
    plt.xlabel("Emotion")
    plt.ylabel("Sample Count")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_training_curves(history, save_prefix: Path) -> None:
    hist = history.history

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].plot(hist.get("accuracy", []), label="Train Accuracy")
    axes[0].plot(hist.get("val_accuracy", []), label="Val Accuracy")
    axes[0].set_title("Training vs Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(hist.get("loss", []), label="Train Loss")
    axes[1].plot(hist.get("val_loss", []), label="Val Loss")
    axes[1].set_title("Training vs Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{save_prefix}_training_curves.png", dpi=150)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_multiclass_roc(
    y_true_idx: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    save_path: Path,
) -> None:
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true_idx, classes=list(range(n_classes)))

    plt.figure(figsize=(8, 6))
    plotted_any = False

    for i in range(n_classes):
        if np.unique(y_true_bin[:, i]).size < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        class_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC={class_auc:.2f})")
        plotted_any = True

    if not plotted_any:
        return

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.title("One-vs-Rest ROC Curves")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, class_names: List[str], save_dir: Path) -> Dict:
    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    plot_confusion_matrix(y_true, y_pred, class_names, save_dir / "confusion_matrix.png")
    plot_multiclass_roc(y_true, y_prob, class_names, save_dir / "roc_curve.png")

    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def train_one_model(
    model_name: str,
    data: Dict,
    epochs: int,
    batch_size: int,
    output_dir: Path,
) -> Dict:
    class_names = data["label_encoder"].classes_.tolist()
    num_classes = len(class_names)
    input_shape = data["X_train"].shape[1:]

    model = get_model(model_name, input_shape=input_shape, num_classes=num_classes)
    callbacks, best_checkpoint_path = get_callbacks(str(output_dir), model_name)

    print(f"\n[INFO] Training model: {model_name.upper()}")
    history = model.fit(
        data["X_train"],
        data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    model_output_dir = output_dir / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    plot_training_curves(history, model_output_dir / model_name)

    # Evaluate best checkpoint if available
    best_model = load_model(best_checkpoint_path) if Path(best_checkpoint_path).exists() else model

    metrics = evaluate_model(
        best_model,
        data["X_test"],
        data["y_test"],
        class_names=class_names,
        save_dir=model_output_dir,
    )

    # Keep a complete model artifact per architecture
    full_model_path = model_output_dir / f"{model_name}_final.h5"
    best_model.save(full_model_path)

    return {
        "model_name": model_name,
        "history": history.history,
        "metrics": metrics,
        "model_path": str(full_model_path),
    }


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = PreprocessConfig(sample_rate=args.sample_rate, duration=args.duration)

    data = prepare_datasets(
        dataset_dir=args.dataset_dir,
        output_dir=str(output_dir),
        cfg=cfg,
        use_augmentation=not args.no_augmentation,
        max_files=args.max_files,
    )

    # Emotion distribution from original split labels
    plot_emotion_distribution(
        data["y_train_idx"],
        data["label_encoder"].classes_.tolist(),
        output_dir / "emotion_distribution.png",
    )

    models_to_run = ["cnn", "rnn", "lstm", "hybrid"] if args.model == "all" else [args.model]

    results = []
    for model_name in models_to_run:
        results.append(
            train_one_model(
                model_name=model_name,
                data=data,
                epochs=args.epochs,
                batch_size=args.batch_size,
                output_dir=output_dir,
            )
        )

    # Pick best by weighted F1 score and save required final model file
    best_result = max(results, key=lambda r: r["metrics"]["f1_weighted"])
    best_model = load_model(best_result["model_path"])

    final_model_path = output_dir / "speech_emotion_model.h5"
    best_model.save(final_model_path)

    summary = {
        "best_model": best_result["model_name"],
        "final_model_path": str(final_model_path),
        "all_results": [{"model": r["model_name"], **r["metrics"]} for r in results],
        "expected_accuracy_note": {
            "single_dataset": "typically ~0.80-0.88 (depends on data quality and class balance)",
            "combined_dataset": "can approach ~0.88-0.96 with strong preprocessing + tuning",
        },
    }

    with open(output_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[INFO] Training complete")
    print(f"       Best model: {summary['best_model']}")
    print(f"       Final saved model: {summary['final_model_path']}")


if __name__ == "__main__":
    main()
