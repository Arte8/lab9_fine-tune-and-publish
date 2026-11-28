
import pandas as pd
from sklearn.model_selection import train_test_split

from tickets_data import make_tickets

SPLIT_SEED = 42
EXPERIMENT_SEEDS = (42, 123, 2026)
SAMPLE_SIZES = (50, 100, 300)

LABELS = ("account", "bike_fault", "billing", "station")

LABEL_TO_ID = {
    label: index for index, label in enumerate(LABELS)
}

ID_TO_LABEL = {
    index: label for label, index in LABEL_TO_ID.items()
}


def load_data() -> pd.DataFrame:
    """Generate the original ticket dataset."""
    return make_tickets()


def split_data(
    df: pd.DataFrame,
    seed: int = SPLIT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified 60/20/20 dataset partitions."""

    train, remaining = train_test_split(
        df,
        test_size=0.40,
        stratify=df["label"],
        random_state=seed,
    )

    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        stratify=remaining["label"],
        random_state=seed,
    )

    return train, validation, test


def sample_training(
    train: pd.DataFrame,
    n: int,
    seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    """Draw a stratified sample from the training rows."""

    if n < train["label"].nunique() or n > len(train):
        raise ValueError("Invalid training sample size.")

    if n == len(train):
        return train.sample(frac=1, random_state=seed)

    sample, _ = train_test_split(
        train,
        train_size=n,
        stratify=train["label"],
        random_state=seed,
    )

    if sample["label"].nunique() != train["label"].nunique():
        raise ValueError("Sample does not contain every label.")

    return sample


def main() -> None:
    """Verify dataset preparation."""

    df = load_data()
    train, validation, test = split_data(df)

    print("Total rows:", len(df))
    print("Training rows:", len(train))
    print("Validation rows:", len(validation))
    print("Test rows:", len(test))

    train_ids = set(train["ticket_id"])
    validation_ids = set(validation["ticket_id"])
    test_ids = set(test["ticket_id"])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    print("\nNo overlapping ticket IDs.")

    for size in SAMPLE_SIZES:
        sample = sample_training(train, size)

        print(f"\nSample size: {len(sample)}")
        print(sample["label"].value_counts())


if __name__ == "__main__":
    main()
