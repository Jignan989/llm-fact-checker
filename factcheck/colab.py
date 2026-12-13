"""Bootstrap a Colab kernel and persist experiment outputs across reconnects."""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import subprocess
import sys
from getpass import getpass
from pathlib import Path

LOG = logging.getLogger(__name__)


def sync_checkpoint(folder: Path) -> None:
    """Mirror checkpoint files to the private dataset if Drive is unavailable."""
    repo = os.environ.get("FACTCHECK_HF_REPO")
    if not repo:
        return
    from huggingface_hub import HfApi

    try:
        HfApi(token=os.environ["FACTCHECK_HF_TOKEN"]).upload_folder(
            folder_path=folder, path_in_repo=folder.name, repo_id=repo, repo_type="dataset",
            allow_patterns=["config.yaml", "predictions.jsonl", "predictions.run.json", "calibration.json", "metrics.json"],
        )
    except Exception as exc:
        LOG.warning("Checkpoint sync failed for %s (%s); local checkpoint remains available",
                    folder.name, type(exc).__name__)


def setup(project: Path):
    """Install missing extras, attempt durable storage, and return notebook helpers."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU (T4) Colab runtime from VS Code's Select Kernel menu.")
    os.environ.setdefault("HF_HOME", "/content/factcheck-hf-cache")

    def run_script(name: str, *args) -> None:
        subprocess.run([sys.executable, str(project / "scripts" / name), *map(str, args)],
                       check=True, cwd=project)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"],
                   check=True, cwd=project)
    missing = {
        "transformers": "transformers>=4.49", "datasets": "datasets>=3.2", "spacy": "spacy>=3.8",
        "seaborn": "seaborn>=0.13", "pytest": "pytest", "ipykernel": "ipykernel",
        "pyarrow": "pyarrow", "huggingface_hub": "huggingface_hub",
    }
    needed = [package for module, package in missing.items() if importlib.util.find_spec(module) is None]
    if needed:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *needed], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True, cwd=project)
    if importlib.util.find_spec("en_core_web_sm") is None:
        subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)

    root = Path("/content/factcheck-work")
    api = repo = None
    try:
        from google.colab import drive

        drive.mount("/content/drive")
        mounted = Path("/content/drive/MyDrive")
        if not mounted.is_dir():
            raise OSError("Google Drive is not mounted")
        root = mounted / "llm-fact-checker"
        root.mkdir(parents=True, exist_ok=True)
        test = root / ".write-test"
        test.touch()
        test.unlink()
    except Exception as exc:
        print(f"Drive unavailable ({type(exc).__name__}).")
        candidate = input("Private HF dataset repo (owner/name), or Enter for notebook summaries: ").strip()
        if candidate:
            try:
                from huggingface_hub import HfApi, snapshot_download

                token = getpass("HF token with write access to that dataset: ")
                candidate_api = HfApi(token=token)
                candidate_api.create_repo(candidate, repo_type="dataset", private=True, exist_ok=True)
                if not candidate_api.repo_info(candidate, repo_type="dataset").private:
                    raise ValueError("The dataset repository must be private")
                snapshot_download(candidate, repo_type="dataset", local_dir=root / "outputs", token=token,
                                  ignore_patterns=[".gitattributes"])
                os.environ["FACTCHECK_HF_TOKEN"] = token
                os.environ["FACTCHECK_HF_REPO"] = candidate
                api, repo = candidate_api, candidate
            except Exception as fallback_error:
                print(f"HF storage unavailable ({type(fallback_error).__name__}). Notebook summaries will be printed.")

    output = root / "outputs"
    cache = root / "cache"
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    def save_results() -> None:
        if api and repo:
            try:
                api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=output,
                                  ignore_patterns=[".cache/**", "*.part"])
                print(f"Saved results in the private dataset {repo}")
                return
            except Exception as exc:
                print(f"HF upload failed ({type(exc).__name__}). Printing compact JSON summaries.")
        if str(root).startswith("/content/drive/"):
            print(f"Results are saved to {output}")
            return
        fields = {"name", "n", "answers", "macro_f1", "bootstrap_95", "hallucination", "page_recall_at_k",
                  "latency_ms_per_claim", "answer_spearman", "hardware"}
        summaries = []
        for path in sorted(output.glob("*/metrics.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            summaries.append({key: value for key, value in payload.items() if key in fields})
        print(json.dumps(summaries, separators=(",", ":"), ensure_ascii=False))

    return output, cache, run_script, save_results
