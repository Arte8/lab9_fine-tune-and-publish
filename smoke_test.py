import gc

import torch

from evaluate import calculate_scores
from finetune import (
    count_parameters,
    get_device,
    predict_labels,
    train_model,
)
from prepare import load_data, sample_training, split_data


def main():
    """Verify both fine-tuning strategies on a small sample."""

    train, validation, _ = split_data(load_data())

    sample = sample_training(train, 20, seed=42)

    print("Device:", get_device())
    print("Training rows:", len(sample))
    print("Validation rows:", len(validation))

    for variant in ("head_only", "full"):
        print("\n" + "=" * 60)
        print("Testing:", variant)
        print("=" * 60)

        model, tokenizer, history = train_model(
            sample,
            validation,
            variant=variant,
            seed=42,
            epochs=1,
        )

        total, trainable = count_parameters(model)

        print("Total parameters:", total)
        print("Trainable parameters:", trainable)
        print("Training history:", history)

        predictions = predict_labels(
            model,
            tokenizer,
            validation["text"].tolist(),
        )

        scores = calculate_scores(
            validation["label"],
            predictions,
        )

        print("Validation scores:", scores)

        del model
        del tokenizer

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nBoth training smoke tests completed.")


if __name__ == "__main__":
    main()
