"""Logging, persistence, plotting, and fuzzy-rule utilities."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def create_run_dir(base_dir: str | Path = "history") -> Path:
    """Creates a timestamped run directory.

    Args:
        base_dir: Parent directory for all experiment histories.

    Returns:
        Newly created run directory path.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(base_dir) / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def configure_logging(run_dir: Path) -> logging.Logger:
    """Configures console and file logging.

    Args:
        run_dir: Directory where train.log should be saved.

    Returns:
        Configured logger.
    """
    logger = logging.getLogger("ga_anfis")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def linguistic_label(value: float, low_threshold: float = 0.33, high_threshold: float = 0.66) -> str:
    """Maps a normalized center into a linguistic fuzzy label.

    Args:
        value: Normalized Gaussian center.
        low_threshold: Upper bound for LOW.
        high_threshold: Lower bound for HIGH.

    Returns:
        LOW, MEDIUM, or HIGH.
    """
    if value < low_threshold:
        return "LOW"
    if value > high_threshold:
        return "HIGH"
    return "MEDIUM"


def extract_rules(engine, chromosome: np.ndarray, feature_names: list[str]) -> list[str]:
    """Extracts human-readable linguistic rules from an ANFIS chromosome.

    Args:
        engine: ANFIS engine with decode support.
        chromosome: Winning chromosome.
        feature_names: Ordered input feature names.

    Returns:
        List of readable IF-THEN rules.
    """
    centers, _, consequents, mask = engine.decode(chromosome)
    rules = []
    for rule_idx, is_active in enumerate(mask):
        if not is_active:
            continue
        ranked_features = np.argsort(np.abs(consequents[rule_idx, :-1]))[::-1][:2]
        clauses = [
            f"{feature_names[feature_idx]} is {linguistic_label(centers[rule_idx, feature_idx])}"
            for feature_idx in ranked_features
        ]
        risk = "HIGH" if consequents[rule_idx, -1] >= 0 else "LOW"
        rules.append(f"Rule {len(rules) + 1}: IF {' AND '.join(clauses)} THEN Risk is {risk}")
    return rules


def save_json(payload: dict, path: str | Path) -> None:
    """Saves a dictionary as formatted JSON.

    Args:
        payload: JSON-serializable dictionary.
        path: Destination path.
    """
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_convergence_plot(history: list[float], path: str | Path) -> None:
    """Saves a fitness convergence plot.

    Args:
        history: Best fitness by generation.
        path: Destination PNG path.
    """
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(history) + 1), history, color="#0f766e", linewidth=2)
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title("GA-ANFIS Convergence")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_confusion_matrix_plot(matrix: np.ndarray, path: str | Path) -> None:
    """Saves a confusion matrix heatmap.

    Args:
        matrix: 2x2 confusion matrix.
        path: Destination PNG path.
    """
    plt.figure(figsize=(5, 4))
    plt.imshow(matrix, cmap="Blues")
    plt.title("GA-ANFIS Confusion Matrix")
    plt.xticks([0, 1], ["Pred 0", "Pred 1"])
    plt.yticks([0, 1], ["True 0", "True 1"])
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            plt.text(col, row, str(matrix[row, col]), ha="center", va="center", color="#111827")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_roc_curve_plot(fpr: np.ndarray, tpr: np.ndarray, auc_score: float, path: str | Path) -> None:
    """Saves a ROC curve plot.

    Args:
        fpr: False positive rates.
        tpr: True positive rates.
        auc_score: ROC-AUC value.
        path: Destination PNG path.
    """
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#2563eb", linewidth=2, label=f"ROC-AUC = {auc_score:.3f}")
    plt.plot([0, 1], [0, 1], color="#6b7280", linestyle="--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("GA-ANFIS ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_rule_vs_accuracy_plot(rule_counts: list[int], accuracies: list[float], path: str | Path) -> None:
    """Saves a rule-count versus accuracy plot.

    Args:
        rule_counts: Active rule counts to display.
        accuracies: Accuracy observed for each rule count.
        path: Destination PNG path.
    """
    plt.figure(figsize=(7, 5))
    plt.plot(rule_counts, accuracies, marker="o", color="#7c3aed", linewidth=2)
    plt.xlabel("Active Rules")
    plt.ylabel("Accuracy")
    plt.title("Rule Count vs Accuracy")
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_multi_roc_curve_plot(curves: dict[str, dict], path: str | Path) -> None:
    """Saves ROC curves for multiple models.

    Args:
        curves: Mapping of model name to fpr, tpr, and auc values.
        path: Destination PNG path.
    """
    plt.figure(figsize=(7, 6))
    for model_name, values in curves.items():
        plt.plot(
            values["fpr"],
            values["tpr"],
            linewidth=2,
            label=f"{model_name} AUC={values['auc']:.3f}",
        )
    plt.plot([0, 1], [0, 1], color="#6b7280", linestyle="--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Cross-Validated ROC Curves")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_confusion_matrices_plot(matrices: dict[str, np.ndarray], path: str | Path) -> None:
    """Saves a compact grid of confusion matrices.

    Args:
        matrices: Mapping of model name to 2x2 confusion matrix.
        path: Destination PNG path.
    """
    n_models = len(matrices)
    cols = min(3, n_models)
    rows = int(np.ceil(n_models / cols))
    plt.figure(figsize=(cols * 4, rows * 3.6))
    for index, (model_name, matrix) in enumerate(matrices.items(), start=1):
        ax = plt.subplot(rows, cols, index)
        ax.imshow(matrix, cmap="Blues")
        ax.set_title(model_name)
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color="#111827")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
