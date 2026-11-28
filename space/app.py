
import os
from functools import lru_cache

import gradio as gr
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

MODEL_PATH = os.environ.get("MODEL")
MAX_LENGTH = 128

QUEUE_NAMES = {
    "account": "Account",
    "bike_fault": "Bike Fault",
    "billing": "Billing",
    "station": "Station",
}


@lru_cache(maxsize=1)
def get_model():
    """Load the published model and tokenizer."""

    if not MODEL_PATH:
        raise RuntimeError(
            "The MODEL environment variable is not configured."
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.to("cpu")
    model.eval()

    return model, tokenizer


def classify_ticket(message):
    """Return queue probabilities and the predicted queue."""

    if not isinstance(message, str) or not message.strip():
        return {}, "Please enter a customer support message."

    model, tokenizer = get_model()

    inputs = tokenizer(
        message.strip(),
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(
            logits,
            dim=-1,
        )[0].tolist()

    scores = {}

    for index, probability in enumerate(probabilities):
        label = model.config.id2label[index]

        display_name = QUEUE_NAMES.get(label, label)

        scores[display_name] = float(probability)

    predicted = max(scores, key=scores.get)

    result = (
        f"Predicted queue: {predicted}\n"
        f"Confidence: {scores[predicted]:.2%}"
    )

    return scores, result


def build_demo():
    """Construct the public Gradio application."""

    with gr.Blocks(title="Lakeshore Ticket Sorter") as demo:
        gr.Markdown(
            """
# Lakeshore Ticket Sorter

AI-powered bicycle-sharing support ticket classification.

**Humber College | AIGC 5005 | Lab 09**
"""
        )

        message = gr.Textbox(
            label="Customer support message",
            placeholder="Describe your issue...",
            lines=5,
        )

        submit = gr.Button(
            "Classify ticket",
            variant="primary",
        )

        probabilities = gr.Label(
            label="Classification probabilities",
            num_top_classes=4,
        )

        result = gr.Textbox(
            label="Classification result",
            interactive=False,
            lines=2,
        )

        submit.click(
            fn=classify_ticket,
            inputs=message,
            outputs=[probabilities, result],
        )

        gr.Examples(
            examples=[
                ["I cannot access my account."],
                ["The bicycle has a broken pedal."],
                ["My credit card was charged twice."],
                ["The docking station is not responding."],
            ],
            inputs=message,
        )

        gr.Markdown(
            """
### Limitations

This model was trained on invented support messages.
It is an educational prototype and may produce
incorrect classifications.

Do not submit personal or confidential information.
"""
        )

    return demo


if __name__ == "__main__":
    build_demo().launch()
