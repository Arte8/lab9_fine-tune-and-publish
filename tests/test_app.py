import numpy as np
import pytest

import app


@pytest.mark.parametrize("message", ["", " ", "   ", None])
def test_empty_message(message):
    scores, result = app.classify_ticket(message)

    assert scores == {}
    assert "Please enter" in result


def test_probabilities_sum_to_one(monkeypatch):
    monkeypatch.setattr(
        app,
        "get_model",
        lambda: (None, None),
    )

    monkeypatch.setattr(
        app,
        "predict_proba",
        lambda *args: np.array(
            [[0.10, 0.70, 0.10, 0.10]]
        ),
    )

    scores, result = app.classify_ticket(
        "My bicycle has a broken wheel."
    )

    assert len(scores) == 4
    assert sum(scores.values()) == pytest.approx(1.0)
    assert "Bike Fault" in result
    assert scores["Bike Fault"] == pytest.approx(0.70)


def test_build_demo():
    demo = app.build_demo()

    assert demo is not None