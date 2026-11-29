import os
from functools import lru_cache

import gradio as gr
import spaces
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

MODEL_ID = os.environ.get(
    "MODEL",
    "arte8/lakeshore-ticket-sorter",
)

QUEUE_NAMES = {
    "account": "Account",
    "bike_fault": "Bike Fault",
    "billing": "Billing",
    "station": "Station",
}


@lru_cache(maxsize=1)
def get_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

    model.eval()

    return model, tokenizer

    model.eval()

    return model, tokenizer


@spaces.GPU
def classify_ticket(message):
    if not isinstance(message, str) or not message.strip():
        return {}, "Please enter a customer support message."

    model, tokenizer = get_model()

    device = torch.device("cuda")
    model = model.to(device)

    inputs = tokenizer(
        message.strip(),
        return_tensors="pt",
        truncation=True,
        max_length=128,
    ).to(device)

    try:
        with torch.inference_mode():
            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)[0].cpu()
    finally:
        model.to("cpu")

    scores = {}

    for index, probability in enumerate(probabilities):
        label = model.config.id2label[index]
        display_name = QUEUE_NAMES.get(label, label)
        scores[display_name] = float(probability)

    predicted_queue = max(scores, key=scores.get)
    confidence = scores[predicted_queue]

    result = f"Predicted queue: {predicted_queue}\nConfidence: {confidence:.2%}"

    return scores, result


def build_demo():
    with gr.Blocks(title="Lakeshore Ticket Sorter") as demo:
        gr.Markdown(
            """
# Lakeshore Ticket Sorter

AI-powered bicycle-sharing customer support classification.

**Humber College | AIGC 5005 | Lab 09**

This application uses a fully fine-tuned DistilBERT model
trained on 300 synthetic customer support messages.

### Model performance

- Validation accuracy: 91.67%
- Held-out test accuracy: 87.50%
- Held-out test macro F1: 87.76%
"""
        )

        message = gr.Textbox(
            label="Customer support message",
            placeholder="Describe your issue here...",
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
                ["The bicycle brakes are broken."],
                ["I was charged twice for my rental."],
                ["The docking station is not responding."],
            ],
            inputs=message,
        )

        gr.Markdown(
            """
### Limitations

This model was trained on invented customer support data.
Predictions may be incorrect for ambiguous, unfamiliar,
or mixed-topic messages.

This application is an educational prototype and should
not replace human review.
"""
        )

    return demo


if __name__ == "__main__":
    build_demo().launch()
