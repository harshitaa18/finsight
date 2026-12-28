"""Stage and upload the FinSight Hugging Face Space.

  uv run python deploy/push_space.py --space USER/finsight --dump chunks.dump

Copies the app code, UI, the index dump (restored into Postgres inside the image at build time)
and the 84 eval filings' PDFs (for citation page previews) into a staging dir and uploads it
with huggingface_hub (token: HF_TOKEN or the local HF login).
Secrets (GEMINI_API_KEY, LANGFUSE_*) are set on the Space, never uploaded.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def stage(dst: Path, args) -> None:
    from finsight.data import load_questions

    for f in ["pyproject.toml", "uv.lock"]:
        shutil.copy(ROOT / f, dst / f)
    for f in ["Dockerfile", "README.md", "start.sh"]:
        shutil.copy(ROOT / "deploy" / "hf-space" / f, dst / f)
    shutil.copytree(ROOT / "src", dst / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "api", dst / "api", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "ui", dst / "ui", ignore=shutil.ignore_patterns("node_modules", ".next", "out"))
    shutil.copy(args.dump, dst / "chunks.dump")
    (dst / "pdfs").mkdir()
    for name in sorted({q.doc_name for q in load_questions()}):
        shutil.copy(ROOT / "data/raw/financebench/pdfs" / f"{name}.pdf", dst / "pdfs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True)
    ap.add_argument("--dump", required=True, help="pg_dump -Fc of the chunks table (see the data-snapshot branch)")
    a = ap.parse_args()
    api = HfApi()
    api.create_repo(a.space, repo_type="space", space_sdk="docker", exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        stage(Path(d), a)
        api.upload_folder(repo_id=a.space, repo_type="space", folder_path=d, commit_message="Deploy FinSight")
    print(f"https://huggingface.co/spaces/{a.space}")


if __name__ == "__main__":
    main()
