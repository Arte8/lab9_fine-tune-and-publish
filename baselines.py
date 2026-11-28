
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from prepare import (
    EXPERIMENT_SEEDS,
    SAMPLE_SIZES,
    load_data,
    sample_training,
    split_data,
)


def build_majority_baseline() -> DummyClassifier:
    """Create the majority-class baseline."""
    return DummyClassifier(strategy="most_frequent")


def build_tfidf_baseline(seed: int = 42) -> Pipeline:
    """Create a TF-IDF logistic regression pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )


def main() -> None:
    """Evaluate both baselines on identical validation rows."""

    df = load_data()
    train, validation, _ = split_data(df)

    for size in SAMPLE_SIZES:
        for seed in EXPERIMENT_SEEDS:
            sample = sample_training(train, size, seed)

            x_train = sample["text"]
            y_train = sample["label"]

            x_val = validation["text"]
            y_val = validation["label"]

            models = {
                "majority": build_majority_baseline(),
                "tfidf": build_tfidf_baseline(seed),
            }

            print(f"\nSample size: {size} | Seed: {seed}")
            print("-" * 50)

            for name, model in models.items():
                model.fit(x_train, y_train)
                predictions = model.predict(x_val)

                accuracy = accuracy_score(y_val, predictions)
                macro_f1 = f1_score(
                    y_val,
                    predictions,
                    average="macro",
                    zero_division=0,
                )

                print(
                    f"{name}: "
                    f"Accuracy={accuracy:.4f}, "
                    f"Macro F1={macro_f1:.4f}"
                )


if __name__ == "__main__":
    main()
