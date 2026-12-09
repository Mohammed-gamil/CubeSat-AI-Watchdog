"""Upload the OrbitFiLM-TCN v2.1 release bundle to Hugging Face Hub."""

import argparse
import os
from pathlib import Path
from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload OrbitFiLM-TCN v2.1 checkpoint bundle to Hugging Face Hub")
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Target Hugging Face model repo ID (defaults to <authenticated_user>/OrbitFiLM-TCN-CubeSat-FDIR)",
    )
    parser.add_argument("--private", action="store_true", help="Create a private model repository instead of public")
    args = parser.parse_args()

    release_dir = Path(__file__).resolve().parent
    token = os.environ.get("HF_TOKEN") or True
    api = HfApi(token=token)
    who = api.whoami()
    username = who.get("name", "Medochi")
    print(f"Authenticated on Hugging Face as: {username}")
    repo_id = args.repo_id or f"{username}/OrbitFiLM-TCN-CubeSat-FDIR"

    repo_url = api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )
    print(f"Target repository ready: {repo_url}")

    api.upload_folder(
        folder_path=str(release_dir),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["upload_to_hf.py", "__pycache__/*"],
        commit_message="Upload OrbitFiLM-TCN v2.1 INT8 QAT checkpoint, C99 weights header, and verified metrics",
    )
    print(f"Upload complete: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
