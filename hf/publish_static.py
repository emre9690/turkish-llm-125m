import argparse
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi

SPACE = Path(__file__).resolve().parent / "static-space"
DEFAULT_MODEL = "eozer1/turkish-llm-125m"
DEFAULT_SPACE = f"{DEFAULT_MODEL}-demo"
REVISION_MARKER = 'const modelRevision = "main";'


def publish_static(api, model_dir, model_repo, space_repo):
    info = api.model_info(model_repo)
    if info.private or info.gated:
        raise ValueError("The browser demo requires a public, ungated model")
    api.create_repo(space_repo, repo_type="space", space_sdk="static", private=False, exist_ok=True)
    space_info = api.space_info(space_repo)
    if space_info.private or space_info.sdk != "static":
        raise ValueError("The browser demo requires a public Static Space")

    commit = api.upload_folder(
        repo_id=model_repo, folder_path=model_dir / "onnx", path_in_repo="onnx",
        allow_patterns=["model.onnx", "model_quantized.onnx"],
        commit_message="Upload browser ONNX model",
    )
    html = (SPACE / "index.html").read_text(encoding="utf-8")
    if not re.fullmatch(r"[0-9a-f]{40}", commit.oid) or REVISION_MARKER not in html:
        raise ValueError("Could not pin the browser demo to the uploaded model commit")
    html = html.replace(DEFAULT_MODEL, model_repo).replace(
        REVISION_MARKER, f'const modelRevision = "{commit.oid}";',
    )
    with TemporaryDirectory() as staging:
        staging = Path(staging)
        shutil.copyfile(SPACE / "README.md", staging / "README.md")
        (staging / "index.html").write_text(html, encoding="utf-8")
        api.upload_folder(repo_id=space_repo, repo_type="space", folder_path=staging,
                          commit_message=f"Pin browser demo to model {commit.oid[:12]}")
    return commit.oid


def main():
    parser = argparse.ArgumentParser(description="Publish ONNX weights and a pinned Static Space")
    parser.add_argument("model_dir", type=Path, help="Exported model directory containing onnx/")
    parser.add_argument("--model-repo", default=DEFAULT_MODEL)
    parser.add_argument("--space-repo", default=DEFAULT_SPACE)
    args = parser.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        parser.error("HF_TOKEN is required")
    revision = publish_static(HfApi(token=token), args.model_dir, args.model_repo, args.space_repo)
    print(f"Model: https://huggingface.co/{args.model_repo}/tree/{revision}")
    print(f"Demo: https://huggingface.co/spaces/{args.space_repo}")


if __name__ == "__main__":
    main()
