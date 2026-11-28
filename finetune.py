import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from prepare import ID_TO_LABEL, LABEL_TO_ID, LABELS

MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 8
EPOCHS = 3
ACCUMULATION_STEPS = 2

LEARNING_RATES = {
    "head_only": 1e-3,
    "full": 2e-5,
}


def set_seed(seed: int) -> None:
    """Seed random number generators for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TicketDataset(Dataset):
    """Tokenized support ticket dataset."""

    def __init__(self, df, tokenizer):
        self.texts = df["text"].tolist()
        self.labels = df["label"].map(LABEL_TO_ID).tolist()
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoding = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=MAX_LENGTH,
        )

        encoding["labels"] = self.labels[index]

        return encoding


def build_model(variant: str, seed: int = 42):
    """Load DistilBERT and configure trainable parameters."""

    if variant not in LEARNING_RATES:
        raise ValueError(f"Unknown training variant: {variant}")

    set_seed(seed)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        label2id=LABEL_TO_ID,
        id2label=ID_TO_LABEL,
    )

    if variant == "head_only":
        for parameter in model.distilbert.parameters():
            parameter.requires_grad = False

    return model


def count_parameters(model):
    """Return total and trainable parameter counts."""

    total = sum(parameter.numel() for parameter in model.parameters())

    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    return total, trainable


def make_loader(
    df,
    tokenizer,
    batch_size,
    shuffle=False,
    seed=42,
):
    """Create a dynamically padded data loader."""

    dataset = TicketDataset(df, tokenizer)

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt",
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        generator=generator,
        num_workers=0,
    )


def validation_accuracy(model, loader, device):
    """Calculate classification accuracy."""

    model.eval()

    predictions = []
    actual = []

    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}

            outputs = model(**batch)

            predicted = outputs.logits.argmax(dim=1)

            predictions.extend(predicted.cpu().tolist())
            actual.extend(batch["labels"].cpu().tolist())

    return float(accuracy_score(actual, predictions))


def train_model(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    variant: str,
    seed: int = 42,
    epochs: int = EPOCHS,
    learning_rate: float | None = None,
):
    """Train DistilBERT and restore the best validation epoch."""

    if epochs < 1:
        raise ValueError("Epochs must be at least one.")

    set_seed(seed)

    device = get_device()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = build_model(variant, seed)
    model.to(device)

    if learning_rate is None:
        learning_rate = LEARNING_RATES[variant]

    train_loader = make_loader(
        train_df,
        tokenizer,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=seed,
    )

    validation_loader = make_loader(
        validation_df,
        tokenizer,
        batch_size=EVAL_BATCH_SIZE,
    )

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
    )

    history = []
    best_accuracy = -1.0
    best_weights = None
    best_epoch = 0

    print(f"\nDevice: {device}")
    print(f"Variant: {variant}")
    print(f"Training rows: {len(train_df)}")
    print(f"Seed: {seed}")
    print(f"Learning rate: {learning_rate}")

    for epoch in range(epochs):
        model.train()

        if variant == "head_only":
            model.distilbert.eval()

        total_loss = 0.0
        total_examples = 0

        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            batch = {key: value.to(device) for key, value in batch.items()}

            outputs = model(**batch)

            batch_count = batch["labels"].size(0)

            total_loss += outputs.loss.item() * batch_count
            total_examples += batch_count

            group_start = (step // ACCUMULATION_STEPS) * ACCUMULATION_STEPS

            group_size = min(
                ACCUMULATION_STEPS,
                len(train_loader) - group_start,
            )

            loss = outputs.loss / group_size
            loss.backward()

            if (step + 1) % ACCUMULATION_STEPS == 0 or step + 1 == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()

        mean_loss = total_loss / total_examples

        accuracy = validation_accuracy(
            model,
            validation_loader,
            device,
        )

        history.append(
            {
                "epoch": epoch + 1,
                "training_loss": mean_loss,
                "validation_accuracy": accuracy,
            }
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {mean_loss:.4f} | "
            f"Validation accuracy: {accuracy:.4f}"
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch + 1

            best_weights = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_weights is not None:
        model.load_state_dict(best_weights)

    model.eval()

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_accuracy:.4f}")

    return model, tokenizer, history


def predict_proba(model, tokenizer, texts):
    """Return probabilities for all four support queues."""

    model.eval()
    device = next(model.parameters()).device

    probabilities = []

    with torch.no_grad():
        for start in range(0, len(texts), EVAL_BATCH_SIZE):
            batch_texts = texts[start : start + EVAL_BATCH_SIZE]

            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )

            inputs = {key: value.to(device) for key, value in inputs.items()}

            outputs = model(**inputs)

            scores = torch.softmax(
                outputs.logits,
                dim=1,
            )

            probabilities.extend(scores.cpu().tolist())

    return np.asarray(probabilities).reshape(-1, len(LABELS))


def predict_labels(model, tokenizer, texts):
    """Return predicted support queue names."""

    probabilities = predict_proba(
        model,
        tokenizer,
        texts,
    )

    return [ID_TO_LABEL[int(index)] for index in probabilities.argmax(axis=1)]
