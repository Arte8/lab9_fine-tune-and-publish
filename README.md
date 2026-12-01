# lab9_fine-tune-and-publish
# Lakeshore Ticket Sorter: fine-tuning against a baseline

**Humber College — AI511**  
**AIGC 5005 — Lab 09: Fine-Tune and Publish**

**Model:** https://huggingface.co/arte8/lakeshore-ticket-sorter

**Space:** https://huggingface.co/spaces/arte8/lakeshore-ticket-sorter

Space deployment status: Running on ZeroGPU.
## What it does

The Lakeshore Ticket Sorter is a natural language processing application that automatically classifies bicycle-sharing customer support messages into four service queues:

- `account` — Account access and membership issues.
- `bike_fault` — Bicycle damage and mechanical problems.
- `billing` — Payments, charges and refunds.
- `station` — Docking station and infrastructure issues.

The project investigates whether fine-tuning a pretrained transformer provides measurable improvements over traditional machine learning baselines.

## How to run it

### Environment setup

```bash
git clone https://github.com/Arte8/lab9_fine-tune-and-publish

from cloned root

cd lab9_fine-tune-and-publish

conda env create -f environment.yml
conda activate lab09-fine-tune-and-publish
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

### Reproduce the experiments

```bash
python run_experiments.py
```

The experiment runner performs 36 experimental runs, generates evaluation reports and saves the selected model.

### Run the local application

```bash
python app.py
```

### Run using the published Hugging Face model

PowerShell:

```powershell
$env:MODEL = "arte8/lakeshore-ticket-sorter"
python app.py
```

## Data and split

The original `tickets_data.py` generates 1,200 synthetic customer support messages.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training pool | 720 | 60% |
| Validation | 240 | 20% |
| Held-out test | 240 | 20% |

The dataset was divided using stratified sampling with a fixed split seed of 42.

Training sample sizes were 50, 100 and 300, with experiment seeds of 42, 123 and 2026.

All methods used the same sampled training rows and validation dataset for each corresponding experiment. The held-out test dataset was reserved for final evaluation.

## Methods

Four classification approaches were evaluated:

1. **Majority baseline:** Predicts the most frequent training label.
2. **TF-IDF:** Converts text into numerical features and applies logistic regression.
3. **Head-only DistilBERT:** Freezes the pretrained transformer encoder and trains the classification head.
4. **Full DistilBERT:** Updates all model parameters during fine-tuning.

The pretrained model was `distilbert/distilbert-base-uncased`.

| Hyperparameter | Value |
|---|---|
| Maximum sequence length | 128 |
| Training batch size | 4 |
| Gradient accumulation steps | 2 |
| Epochs | 3 |
| Head-only learning rate | 0.001 |
| Full fine-tuning learning rate | 0.00002 |
| GPU | NVIDIA GeForce GTX 1650 |
| Total experiments | 36 |

Model selection was based on validation performance rather than held-out test performance.

## Results

### Mean validation accuracy across three seeds

| Method | 50 samples | 100 samples | 300 samples |
|---|---:|---:|---:|
| Majority | 28.75% | 28.75% | 28.75% |
| TF-IDF | 67.92% | 79.31% | 86.53% |
| Head-only | 61.94% | 67.78% | 80.00% |
| Full fine-tuning | 50.83% | 77.22% | 90.14% |

### Validation accuracy ranges

| Method | 50 samples | 100 samples | 300 samples |
|---|---|---|---|
| Majority | 28.75–28.75% | 28.75–28.75% | 28.75–28.75% |
| TF-IDF | 66.67–68.75% | 75.42–83.75% | 86.25–86.67% |
| Head-only | 50.83–70.00% | 62.50–71.67% | 78.75–80.83% |
| Full fine-tuning | 37.92–61.67% | 72.50–83.75% | 88.33–91.67% |

### Learning curve

![Learning curve](reports/learning_curve.png)

TF-IDF achieved the strongest performance with smaller training datasets. Full fine-tuning achieved the highest mean validation accuracy at 300 training examples.

### Final evaluation

The selected model used full fine-tuning, 300 training examples and seed 42.

| Metric | Majority | TF-IDF | Full DistilBERT |
|---|---:|---:|---:|
| Validation accuracy | 28.75% | 86.25% | 91.67% |
| Validation macro F1 | 11.17% | 86.41% | 91.94% |
| Test accuracy | 29.17% | 83.75% | 87.50% |
| Test macro F1 | 11.29% | 83.70% | 87.76% |
| 40-message accuracy | 25.00% | 92.50% | 95.00% |
| 40-message macro F1 | 10.00% | 92.61% | 95.00% |

Full fine-tuning improved held-out test accuracy by 3.75 percentage points over TF-IDF.

### Confusion matrix

![Confusion matrix](reports/confusion_matrix.png)

### Experiment artifacts

- [Complete experiment results](reports/results.csv)
- [Aggregated results](reports/summary.csv)
- [Learning curve](reports/learning_curve.png)
- [Confusion matrix](reports/confusion_matrix.png)
- [Final evaluation](reports/final.json)

## Your own 40 messages

The supplementary evaluation dataset contains 40 messages, with ten messages per service queue.

The dataset was excluded from training and model selection.

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| Majority | 25.00% | 10.00% |
| TF-IDF | 92.50% | 92.61% |
| Full DistilBERT | 95.00% | 95.00% |

Full DistilBERT correctly classified 38 of the 40 messages.

The supplementary dataset is available at `data/own_messages.csv`.

The authorship and provenance of these messages must be accurately documented before final submission.

## Publishing

The trained model was successfully published to Hugging Face.

Model: https://huggingface.co/arte8/lakeshore-ticket-sorter

Space: https://huggingface.co/spaces/arte8/lakeshore-ticket-sorter

CPU Basic hosting returned HTTP 402 Payment Required. The application was subsequently configured for free ZeroGPU hosting.

The ZeroGPU application is deployed successfully, and live
inference has been verified. GPU inference remains subject
to Hugging Face usage quotas.
Authentication credentials and trained model weights are excluded from the GitHub repository.

## Tests

Run the automated test suite:

```bash
python -m pytest tests -v
```

Run the formatting and linting checks:

```bash
python -m ruff format --check .
python -m ruff check .
```

The automated tests cover data preparation, baseline classifiers, model evaluation and other application components implemented in the test directory.

## Limitations

- The training dataset consists of invented customer support messages rather than real customer records.
- Ambiguous and mixed-topic messages may be misclassified.
- The model supports only four predefined service queues.
- Full fine-tuning requires more computational resources than TF-IDF.
- The supplementary evaluation dataset contains only 40 messages.
- Three experimental seeds provide limited evidence about performance variability.
- The application is an educational prototype and should not replace human review in production environments.
