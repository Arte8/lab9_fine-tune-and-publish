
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
    SAMPLE_SIZES,
    load_data,
    sample_training,
    split_data,
)

REPORTS_DIR = Path("reports")


def run_experiments():
    """Compare all methods on identical training samples."""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    train, validation, _ = split_data(df)

    results = []

    total_runs = (
        len(SAMPLE_SIZES)
        * len(EXPERIMENT_SEEDS)
        * 4
    )

    run_number = 0

    for size in SAMPLE_SIZES:
        for seed in EXPERIMENT_SEEDS:

            sample = sample_training(
                train,
                size,
                seed,
            )

            x_train = sample["text"]
            y_train = sample["label"]

            x_val = validation["text"]
            y_val = validation["label"]

            models = {
                "majority": build_majority_baseline(),
                "tfidf": build_tfidf_baseline(seed),
            }

            for method, model in models.items():

                run_number += 1

                print(
                    f"\nRun {run_number}/{total_runs}: "
                    f"{method}, n={size}, seed={seed}"
                )

                model.fit(x_train, y_train)

                predictions = model.predict(x_val)

                scores = calculate_scores(
                    y_val,
                    predictions,
                )

                results.append(
                    {
                        "method": method,
                        "sample_size": size,
                        "seed": seed,
                        "learning_rate": None,
                        "epochs": None,
                        "best_epoch": None,
                        "epoch_history": None,
                        **scores,
                    }
                )

                save_results(results)

                print(scores)

            for variant in ("head_only", "full"):

                run_number += 1

                print(
                    f"\nRun {run_number}/{total_runs}: "
                    f"{variant}, n={size}, seed={seed}"
                )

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
                    x_val.tolist(),
                )

                scores = calculate_scores(
                    y_val,
                    predictions,
                )

                best_epoch = max(
                    history,
                    key=lambda row: row["validation_accuracy"],
                )["epoch"]

                results.append(
                    {
                        "method": variant,
                        "sample_size": size,
                        "seed": seed,
                        "learning_rate": LEARNING_RATES[variant],
                        "epochs": EPOCHS,
                        "best_epoch": best_epoch,
                        "epoch_history": json.dumps(history),
                        **scores,
                    }
                )

                save_results(results)

                print(scores)

                del model
                del tokenizer

                gc.collect()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    results_df = pd.DataFrame(results)

    summary = summarize_results(results_df)

    summary.to_csv(
        REPORTS_DIR / "summary.csv",
        index=False,
    )

    save_learning_curve(results_df)

    print("\nEXPERIMENT SUMMARY")
    print("=" * 60)
    print(summary.round(4).to_string(index=False))

    return results_df


if __name__ == "__main__":
    run_experiments()
