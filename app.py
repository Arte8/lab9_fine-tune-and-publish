import os
from functools import lru_cache

import gradio as gr

from finetune import predict_proba
from prepare import LABELS
from share import load_model

MODEL_PATH = os.environ.get("MODEL", "model")

QUEUE_NAMES = {
    "account": "Account",
    "bike_fault": "Bike Fault",
    "billing": "Billing",
    "station": "Station",
}


@lru_cache(maxsize=1)
def get_model():
    """Load the model once and reuse it for inference."""

    return load_model(MODEL_PATH)


def classify_ticket(message):
    """Classify a customer support message."""

    if not isinstance(message, str) or not message.strip():
        return {}, "Please enter a customer support message."

    message = message.strip()

    model, tokenizer = get_model()

    probabilities = predict_proba(
        model,
        tokenizer,
        [message],
    )[0]

    scores = {
        label: float(probability)
        for label, probability in zip(
            LABELS,
            probabilities,
            strict=True,
        )
    }

    predicted_label = max(scores, key=scores.get)

    display_scores = {
        QUEUE_NAMES[label]: probability for label, probability in scores.items()
    }

    confidence = scores[predicted_label]

    result = (
        f"Predicted queue: {QUEUE_NAMES[predicted_label]}\nConfidence: {confidence:.2%}"
    )

    return display_scores, result


def build_demo():
    """Build the Gradio user interface."""

    with gr.Blocks(
        title="Lakeshore Ticket Sorter",
    ) as demo:
        gr.Markdown(
            """
# Lakeshore Ticket Sorter

AI-powered customer support ticket classification.

Enter a bicycle-sharing support message to identify
the most appropriate service queue.

**Humber College | AIGC 5005 | Lab 09**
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
                ["I cannot sign into my account."],
                ["The bicycle brakes are not working."],
                ["I was charged twice for my rental."],
                ["The docking station is not accepting my bike."],
            ],
            inputs=message,
        )

        gr.Markdown(
            """
### Limitations

This educational model was trained on synthetic data.
Predictions may be incorrect, particularly for ambiguous
or mixed-topic messages. Human review is recommended.
"""
        )

    return demo


if __name__ == "__main__":
    build_demo().launch()
