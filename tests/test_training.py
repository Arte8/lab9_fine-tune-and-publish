
import pytest
import torch

from finetune import build_model, train_model
from prepare import load_data, sample_training, split_data


@pytest.fixture(scope="module")
def small_dataset():
    train, validation, _ = split_data(load_data())

    return (
        sample_training(train, 8, seed=42),
        sample_training(validation, 8, seed=42),
    )


@pytest.mark.parametrize(
    "variant,should_change",
    [
        ("head_only", False),
        ("full", True),
    ],
)
def test_encoder_weight_changes(
    small_dataset,
    variant,
    should_change,
):
    train, validation = small_dataset

    initial_model = build_model(variant, seed=42)

    initial_weights = {
        name: parameter.detach().cpu().clone()
        for name, parameter
        in initial_model.distilbert.named_parameters()
    }

    del initial_model

    model, _, _ = train_model(
        train,
        validation,
        variant=variant,
        seed=42,
        epochs=1,
    )

    changed = any(
        not torch.equal(
            initial_weights[name],
            parameter.detach().cpu(),
        )
        for name, parameter
        in model.distilbert.named_parameters()
    )

    assert changed == should_change


def test_training_reproducibility(small_dataset):
    train, validation = small_dataset

    model1, _, history1 = train_model(
        train,
        validation,
        variant="head_only",
        seed=42,
        epochs=1,
    )

    weights1 = model1.classifier.weight.detach().cpu().clone()

    del model1

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model2, _, history2 = train_model(
        train,
        validation,
        variant="head_only",
        seed=42,
        epochs=1,
    )

    weights2 = model2.classifier.weight.detach().cpu()

    assert torch.allclose(
        weights1,
        weights2,
        atol=1e-6,
        rtol=1e-5,
    )

    assert history1[0]["training_loss"] == pytest.approx(
        history2[0]["training_loss"],
        abs=1e-5,
    )

    assert (
        history1[0]["validation_accuracy"]
        == history2[0]["validation_accuracy"]
    )
