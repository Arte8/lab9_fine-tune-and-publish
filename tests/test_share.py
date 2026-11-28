
import numpy as np
from transformers import AutoTokenizer

from finetune import MODEL_NAME, build_model, predict_proba
from share import create_model_card, load_model, save_model


def test_model_save_and_reload(tmp_path):
    model = build_model("head_only", seed=42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model.eval()

    messages = [
        "My bicycle has a broken pedal.",
        "I cannot access my account.",
    ]

    original = predict_proba(
        model,
        tokenizer,
        messages,
    )

    save_model(model, tokenizer, tmp_path)

    loaded_model, loaded_tokenizer = load_model(
        tmp_path,
        device="cpu",
    )

    restored = predict_proba(
        loaded_model,
        loaded_tokenizer,
        messages,
    )

    assert np.allclose(
        original,
        restored,
        atol=1e-6,
        rtol=1e-5,
    )


def test_model_card_sections(tmp_path):
    card = create_model_card(
        variant="head_only",
        sample_size=300,
        seed=42,
        validation_accuracy=0.80,
        test_accuracy=0.78,
        test_macro_f1=0.77,
        own_accuracy=0.70,
        own_macro_f1=0.69,
        output_dir=tmp_path,
    )

    content = card.read_text(encoding="utf-8")

    required_sections = [
        "license:",
        "base_model:",
        "pipeline_tag:",
        "## Intended use",
        "## Training data",
        "## Results",
        "## Limitations",
    ]

    for section in required_sections:
        assert section in content
