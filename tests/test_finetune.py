import pytest
from transformers import AutoTokenizer

from finetune import (
    MAX_LENGTH,
    MODEL_NAME,
    TicketDataset,
    build_model,
    count_parameters,
    make_loader,
)
from prepare import LABEL_TO_ID, load_data, sample_training, split_data


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def test_tokenization_truncation(tokenizer):
    """Verify long messages are truncated."""

    df = load_data().head(1).copy()
    df["text"] = "broken bicycle " * 500

    dataset = TicketDataset(df, tokenizer)
    item = dataset[0]

    assert len(item["input_ids"]) == MAX_LENGTH


def test_tokenization_preserves_labels(tokenizer):
    """Verify that tokenization preserves classification labels."""

    df = load_data().head(4)

    dataset = TicketDataset(df, tokenizer)

    for index in range(len(df)):
        expected = LABEL_TO_ID[df.iloc[index]["label"]]

        assert dataset[index]["labels"] == expected


def test_dynamic_padding(tokenizer):
    """Verify batches are padded dynamically."""

    df = load_data().head(2).copy()
    df["text"] = [
        "Broken bike",
        "The bicycle brakes stopped working yesterday",
    ]

    loader = make_loader(
        df,
        tokenizer,
        batch_size=2,
    )

    batch = next(iter(loader))

    assert batch["input_ids"].shape[0] == 2
    assert batch["input_ids"].shape[1] < MAX_LENGTH
    assert batch["labels"].shape[0] == 2


def test_head_only_freezes_body():
    """Verify that the DistilBERT encoder is frozen."""

    model = build_model("head_only", seed=42)

    assert all(
        not parameter.requires_grad for parameter in model.distilbert.parameters()
    )

    assert all(parameter.requires_grad for parameter in model.classifier.parameters())

    total, trainable = count_parameters(model)

    assert 0 < trainable < total


def test_full_model_trainable():
    """Verify full fine-tuning enables all parameters."""

    model = build_model("full", seed=42)

    total, trainable = count_parameters(model)

    assert total == trainable


def test_invalid_variant():
    """Reject unsupported training strategies."""

    with pytest.raises(ValueError):
        build_model("invalid")


def test_sample_for_training():
    """Verify small training samples contain four labels."""

    train, _, _ = split_data(load_data())

    sample = sample_training(train, 20, seed=42)

    assert len(sample) == 20
    assert sample["label"].nunique() == 4
