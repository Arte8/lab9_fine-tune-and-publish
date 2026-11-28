
import argparse
from pathlib import Path

from huggingface_hub import HfApi

MODEL_DIR = Path("model")
SPACE_DIR = Path("space")


def publish_model(repo_id, model_dir=MODEL_DIR):
    """Publish the trained model to Hugging Face Hub."""

    model_dir = Path(model_dir)

    required_files = (
        "config.json",
        "model.safetensors",
        "tokenizer_config.json",
        "README.md",
    )

    for filename in required_files:
        if not (model_dir / filename).is_file():
            raise FileNotFoundError(
                f"Missing model artifact: {filename}"
            )

    api = HfApi()

    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=False,
        exist_ok=True,
    )

    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Publish trained Lakeshore Ticket Sorter",
    )

    url = f"https://huggingface.co/{repo_id}"

    print(f"Model published: {url}")

    return url


def publish_space(repo_id, model_repo_id):
    """Publish the Gradio application to Hugging Face Spaces."""

    required_files = (
        "app.py",
        "requirements.txt",
        "README.md",
    )

    for filename in required_files:
        if not (SPACE_DIR / filename).is_file():
            raise FileNotFoundError(
                f"Missing Space artifact: {filename}"
            )

    api = HfApi()

    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        private=False,
        exist_ok=True,
    )

    api.add_space_variable(
        repo_id=repo_id,
        key="MODEL",
        value=model_repo_id,
    )

    api.upload_folder(
        folder_path=str(SPACE_DIR),
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy Lakeshore Ticket Sorter application",
    )

    url = f"https://huggingface.co/spaces/{repo_id}"

    print(f"Space published: {url}")

    return url


def main():
    parser = argparse.ArgumentParser(
        description="Publish Lakeshore Ticket Sorter"
    )

    parser.add_argument(
        "--model-repo",
        required=True,
        help="Hugging Face model repository ID",
    )

    parser.add_argument(
        "--space-repo",
        help="Hugging Face Space repository ID",
    )

    args = parser.parse_args()

    publish_model(args.model_repo)

    if args.space_repo:
        publish_space(
            args.space_repo,
            args.model_repo,
        )


if __name__ == "__main__":
    main()
