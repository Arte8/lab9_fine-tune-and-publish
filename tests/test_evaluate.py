import json

import pytest

from evaluate import (
    calculate_scores,
    save_confusion_matrix,
    save_json,
)
from prepare import LABELS


def test_perfect_predictions():
    """Verify metrics against perfect predictions."""

    actual = list(LABELS)
    predicted = list(LABELS)

    scores = calculate_scores(actual, predicted)

    assert scores["accuracy"] == pytest.approx(1.0)
    assert scores["macro_f1"] == pytest.approx(1.0)


def test_incorrect_predictions():
    """Verify metrics against completely incorrect predictions."""

    actual = list(LABELS)
    predicted = actual[1:] + actual[:1]

    scores = calculate_scores(actual, predicted)

    assert scores["accuracy"] == pytest.approx(0.0)
    assert scores["macro_f1"] == pytest.approx(0.0)


def test_save_json(tmp_path):
    """Verify that evaluation results are saved correctly."""

    output = tmp_path / "final.json"

    results = {
        "accuracy": 0.85,
        "macro_f1": 0.84,
    }

    save_json(results, output)

    assert output.exists()

    saved = json.loads(output.read_text(encoding="utf-8"))

    assert saved == results


def test_confusion_matrix_saved(tmp_path):
    """Verify that a confusion matrix image is generated."""

    output = tmp_path / "confusion_matrix.png"

    save_confusion_matrix(
        list(LABELS),
        list(LABELS),
        output,
    )

    assert output.exists()
    assert output.stat().st_size > 0
