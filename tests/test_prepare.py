import pandas as pd
import pytest

from prepare import LABELS, load_data, sample_training, split_data


@pytest.mark.parametrize("seed", [42, 123, 2026])
def test_split_sizes_and_overlap(seed):
    """Verify partition sizes and prevent overlapping rows."""

    df = load_data()
    train, validation, test = split_data(df, seed)

    assert len(train) == 720
    assert len(validation) == 240
    assert len(test) == 240

    train_ids = set(train["ticket_id"])
    validation_ids = set(validation["ticket_id"])
    test_ids = set(test["ticket_id"])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    assert train_ids | validation_ids | test_ids == set(df["ticket_id"])


@pytest.mark.parametrize("size", [50, 100, 300])
def test_sample_size(size):
    """Verify the requested sample size."""

    train, _, _ = split_data(load_data())

    sample = sample_training(train, size, seed=42)

    assert len(sample) == size


def test_sample_contains_all_labels():
    """Verify that every classification queue is represented."""

    train, _, _ = split_data(load_data())

    sample = sample_training(train, 50, seed=42)

    assert set(sample["label"]) == set(LABELS)


def test_sample_membership():
    """Verify that samples originate only from training rows."""

    train, validation, test = split_data(load_data())

    sample = sample_training(train, 100, seed=42)

    sample_ids = set(sample["ticket_id"])

    assert sample_ids.issubset(set(train["ticket_id"]))
    assert sample_ids.isdisjoint(set(validation["ticket_id"]))
    assert sample_ids.isdisjoint(set(test["ticket_id"]))


def test_sample_reproducibility():
    """Verify that the same seed produces the same sample."""

    train, _, _ = split_data(load_data())

    first = sample_training(train, 100, seed=42)
    second = sample_training(train, 100, seed=42)

    pd.testing.assert_frame_equal(first, second)


def test_invalid_sample_size():
    """Reject invalid training sample sizes."""

    train, _, _ = split_data(load_data())

    with pytest.raises(ValueError):
        sample_training(train, 1000)
