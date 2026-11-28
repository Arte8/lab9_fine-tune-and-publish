import gc
import json
from pathlib import Path

import pandas as pd
import torch

from baselines import (
    build_majority_baseline,
    build_tfidf_baseline,
)
from evaluate import (
    calculate_scores,
    save_confusion_matrix,
    save_json,
    save_learning_curve,
    save_results,
    summarize_results,
)
from finetune import (
    EPOCHS,
    LEARNING_RATES,
    predict_labels,
    train_model,
)
from prepare import (
    EXPERIMENT_SEEDS,
    LABELS,
    SAMPLE_SIZES,
    load_data,
    sample_training,
    split_data,
)
from share import create_model_card, save_model

REPORTS_DIR = Path("reports")
OWN_MESSAGES_PATH = Path("data/own_messages.csv")
FINAL_SAMPLE_SIZE = 300
FINAL_SEED = 42


def release_memory():
    """Release unused GPU memory between experiments."""

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_own_messages():
    """Validate the independent evaluation dataset."""

    if not OWN_MESSAGES_PATH.is_file():
        raise FileNotFoundError("Missing data/own_messages.csv")

    df = pd.read_csv(OWN_MESSAGES_PATH)

    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("Own messages must contain text and label columns.")

    if len(df) != 40:
        raise ValueError("Exactly 40 independent messages are required.")

    if df[["text", "label"]].isna().any().any():
        raise ValueError("Missing text or label detected.")

    if df["text"].str.strip().eq("").any():
        raise ValueError("Empty message detected.")

    expected = {label: 10 for label in LABELS}

    if df["label"].value_counts().to_dict() != expected:
        raise ValueError("Each queue must contain exactly 10 messages.")

    normalized = df["text"].str.strip().str.casefold()

    if normalized.duplicated().any():
        raise ValueError("Duplicate messages detected.")

    return df


def run_baseline(
    method,
    model,
    sample,
    validation,
    seed,
):
    """Train and evaluate a baseline classifier."""

    model.fit(sample["text"], sample["label"])

    predictions = model.predict(validation["text"])

    scores = calculate_scores(
        validation["label"],
        predictions,
    )

    return {
        "method": method,
        "sample_size": len(sample),
        "seed": seed,
        "learning_rate": None,
        "epochs": None,
        "best_epoch": None,
        "epoch_history": "[]",
        **scores,
    }


def run_transformer(
    variant,
    sample,
    validation,
    seed,
):
    """Train and evaluate a DistilBERT variant."""

    model, tokenizer, history = train_model(
        sample,
        validation,
        variant=variant,
        seed=seed,
        epochs=EPOCHS,
    )

    predictions = predict_labels(
        model,
        tokenizer,
        validation["text"].tolist(),
    )

    scores = calculate_scores(
        validation["label"],
        predictions,
    )

    best_epoch = max(
        history,
        key=lambda row: row["validation_accuracy"],
    )["epoch"]

    result = {
        "method": variant,
        "sample_size": len(sample),
        "seed": seed,
        "learning_rate": LEARNING_RATES[variant],
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "epoch_history": json.dumps(history),
        **scores,
    }

    del model
    del tokenizer

    release_memory()

    return result


def run_grid(train, validation):
    """Execute all 36 validation experiments."""

    results = []

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    for size in SAMPLE_SIZES:
        for seed in EXPERIMENT_SEEDS:
            sample = sample_training(
                train,
                size,
                seed=seed,
            )

            print("\n" + "=" * 60)
            print(f"Sample size: {size} | Seed: {seed}")
            print("=" * 60)

            baseline_models = {
                "majority": build_majority_baseline(),
                "tfidf": build_tfidf_baseline(seed),
            }

            for method, model in baseline_models.items():
                result = run_baseline(
                    method,
                    model,
                    sample,
                    validation,
                    seed,
                )

                results.append(result)

                save_results(results)

                print(result)
                print(f"Progress: {len(results)}/36")

            for variant in ("head_only", "full"):
                result = run_transformer(
                    variant,
                    sample,
                    validation,
                    seed,
                )

                results.append(result)

                save_results(results)

                print(result)
                print(f"Progress: {len(results)}/36")

    results_df = pd.DataFrame(results)

    summary = summarize_results(results_df)

    summary.to_csv(
        REPORTS_DIR / "summary.csv",
        index=False,
    )

    save_learning_curve(results_df)

    print("\nExperiment summary:")
    print(summary.to_string(index=False))

    return results_df


def select_variant(results):
    """Select the fine-tuning strategy using validation only."""

    candidates = results[
        (results["sample_size"] == FINAL_SAMPLE_SIZE)
        & results["method"].isin(["head_only", "full"])
    ]

    ranking = (
        candidates.groupby("method")
        .agg(
            mean_accuracy=("accuracy", "mean"),
            mean_macro_f1=("macro_f1", "mean"),
        )
        .sort_values(
            ["mean_accuracy", "mean_macro_f1"],
            ascending=False,
        )
    )

    selected = ranking.index[0]

    print("\nSelected fine-tuning strategy:", selected)
    print(ranking)

    return selected


def final_evaluation(
    train,
    validation,
    test,
    own_messages,
    results,
):
    """Evaluate the selected model and both baselines."""

    variant = select_variant(results)

    sample = sample_training(
        train,
        FINAL_SAMPLE_SIZE,
        seed=FINAL_SEED,
    )

    print("\n" + "=" * 60)
    print("FINAL MODEL TRAINING")
    print("=" * 60)

    model, tokenizer, history = train_model(
        sample,
        validation,
        variant=variant,
        seed=FINAL_SEED,
        epochs=EPOCHS,
    )

    validation_predictions = predict_labels(
        model,
        tokenizer,
        validation["text"].tolist(),
    )

    validation_scores = calculate_scores(
        validation["label"],
        validation_predictions,
    )

    test_predictions = predict_labels(
        model,
        tokenizer,
        test["text"].tolist(),
    )

    test_scores = calculate_scores(
        test["label"],
        test_predictions,
    )

    own_predictions = predict_labels(
        model,
        tokenizer,
        own_messages["text"].tolist(),
    )

    own_scores = calculate_scores(
        own_messages["label"],
        own_predictions,
    )

    baseline_results = {}

    baseline_models = {
        "majority": build_majority_baseline(),
        "tfidf": build_tfidf_baseline(FINAL_SEED),
    }

    for method, baseline in baseline_models.items():
        baseline.fit(
            sample["text"],
            sample["label"],
        )

        baseline_results[method] = {
            "validation": calculate_scores(
                validation["label"],
                baseline.predict(validation["text"]),
            ),
            "test": calculate_scores(
                test["label"],
                baseline.predict(test["text"]),
            ),
            "own_messages": calculate_scores(
                own_messages["label"],
                baseline.predict(own_messages["text"]),
            ),
        }

    save_confusion_matrix(
        test["label"],
        test_predictions,
    )

    final_results = {
        "selected_variant": variant,
        "sample_size": FINAL_SAMPLE_SIZE,
        "seed": FINAL_SEED,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATES[variant],
        "validation": validation_scores,
        "test": test_scores,
        "own_messages": own_scores,
        "baselines": baseline_results,
        "training_history": history,
    }

    save_json(final_results)

    save_model(model, tokenizer)

    create_model_card(
        variant=variant,
        sample_size=FINAL_SAMPLE_SIZE,
        seed=FINAL_SEED,
        validation_accuracy=validation_scores["accuracy"],
        test_accuracy=test_scores["accuracy"],
        test_macro_f1=test_scores["macro_f1"],
        own_accuracy=own_scores["accuracy"],
        own_macro_f1=own_scores["macro_f1"],
    )

    print("\nFinal evaluation:")
    print(json.dumps(final_results, indent=2))

    del model
    del tokenizer

    release_memory()

    return final_results


def main():
    """Reproduce all experiments and final evaluation."""

    print("=" * 60)
    print("LAKESHORE TICKET SORTER")
    print("AIGC 5005 - LAB 09")
    print("=" * 60)

    own_messages = load_own_messages()

    df = load_data()

    train, validation, test = split_data(df)

    print("Training pool:", len(train))
    print("Validation set:", len(validation))
    print("Test set:", len(test))
    print("Independent messages:", len(own_messages))
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    results = run_grid(train, validation)

    assert len(results) == 36

    final_evaluation(
        train,
        validation,
        test,
        own_messages,
        results,
    )

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
