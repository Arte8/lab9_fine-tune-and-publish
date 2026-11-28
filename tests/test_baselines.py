from sklearn.metrics import accuracy_score

from baselines import (
    build_majority_baseline,
    build_tfidf_baseline,
)
from prepare import load_data, sample_training, split_data


def test_tfidf_beats_majority():
    """Verify that TF-IDF outperforms the majority baseline."""

    train, validation, _ = split_data(load_data())

    sample = sample_training(train, 300, seed=42)

    x_train = sample["text"]
    y_train = sample["label"]

    x_val = validation["text"]
    y_val = validation["label"]

    majority = build_majority_baseline()
    tfidf = build_tfidf_baseline(seed=42)

    majority.fit(x_train, y_train)
    tfidf.fit(x_train, y_train)

    majority_predictions = majority.predict(x_val)
    tfidf_predictions = tfidf.predict(x_val)

    majority_accuracy = accuracy_score(
        y_val,
        majority_predictions,
    )

    tfidf_accuracy = accuracy_score(
        y_val,
        tfidf_predictions,
    )

    assert tfidf_accuracy > majority_accuracy


def test_baseline_prediction_count():
    """Verify that every validation row receives a prediction."""

    train, validation, _ = split_data(load_data())

    sample = sample_training(train, 50, seed=42)

    model = build_tfidf_baseline(seed=42)

    model.fit(sample["text"], sample["label"])

    predictions = model.predict(validation["text"])

    assert len(predictions) == len(validation)
