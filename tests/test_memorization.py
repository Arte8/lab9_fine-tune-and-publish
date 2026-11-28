from sklearn.metrics import accuracy_score

from finetune import predict_labels, train_model
from prepare import load_data, sample_training, split_data


def test_memorize_small_batch():
    """Verify the model can learn a tiny training sample."""

    train, _, _ = split_data(load_data())

    tiny_sample = sample_training(
        train,
        8,
        seed=42,
    )

    model, tokenizer, history = train_model(
        tiny_sample,
        tiny_sample,
        variant="full",
        seed=42,
        epochs=30,
        learning_rate=5e-5,
    )

    predictions = predict_labels(
        model,
        tokenizer,
        tiny_sample["text"].tolist(),
    )

    accuracy = accuracy_score(
        tiny_sample["label"],
        predictions,
    )

    print(f"\nMemorization accuracy: {accuracy:.2%}")
    print(f"Initial loss: {history[0]['training_loss']:.4f}")
    print(f"Final loss: {history[-1]['training_loss']:.4f}")

    assert accuracy >= 0.875

    assert history[-1]["training_loss"] < history[0]["training_loss"]
