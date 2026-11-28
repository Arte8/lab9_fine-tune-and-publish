
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)

from prepare import LABELS

REPORTS_DIR = Path("reports")


def calculate_scores(actual, predicted):
    """Calculate classification performance metrics."""
    return {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=list(LABELS),
                average="macro",
                zero_division=0,
            )
        ),
    }


def save_confusion_matrix(
    actual,
    predicted,
    output_path=REPORTS_DIR / "confusion_matrix.png",
):
    """Generate and save a confusion matrix."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(LABELS),
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=LABELS,
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
    )

    ax.set_title("Lakeshore Ticket Sorter — Confusion Matrix")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def summarize_results(results):
    """Calculate mean and range across experiment seeds."""

    return (
        results.groupby(["method", "sample_size"])
        .agg(
            mean_accuracy=("accuracy", "mean"),
            min_accuracy=("accuracy", "min"),
            max_accuracy=("accuracy", "max"),
            mean_macro_f1=("macro_f1", "mean"),
        )
        .reset_index()
    )


def save_learning_curve(
    results,
    output_path=REPORTS_DIR / "learning_curve.png",
):
    """Plot validation accuracy and range across seeds."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary = summarize_results(results)

    fig, ax = plt.subplots(figsize=(10, 6))

    for method, group in summary.groupby("method"):
        group = group.sort_values("sample_size")

        x = group["sample_size"].to_numpy()
        mean = group["mean_accuracy"].to_numpy()
        lower = group["min_accuracy"].to_numpy()
        upper = group["max_accuracy"].to_numpy()

        ax.plot(
            x,
            mean,
            marker="o",
            linewidth=2,
            label=method,
        )

        ax.fill_between(
            x,
            lower,
            upper,
            alpha=0.15,
        )

    ax.set_title("Lakeshore Ticket Sorter — Learning Curve")
    ax.set_xlabel("Number of Training Examples")
    ax.set_ylabel("Validation Accuracy")
    ax.set_ylim(0, 1)
    ax.set_xticks(sorted(results["sample_size"].unique()))
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_json(
    results,
    output_path=REPORTS_DIR / "final.json",
):
    """Save evaluation results as JSON."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)


def save_results(
    results,
    output_path=REPORTS_DIR / "results.csv",
):
    """Save all experiment runs as a CSV file."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(
        output_path,
        index=False,
    )
