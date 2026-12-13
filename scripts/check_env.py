"""Print import, storage, and connectivity diagnostics on Windows or Colab."""
import argparse
import importlib
import importlib.metadata
import shutil
import sys
from pathlib import Path

PACKAGES = {
    "pip": "pip", "torch": "torch", "transformers": "transformers",
    "datasets": "datasets", "sentence_transformers": "sentence-transformers",
    "rank_bm25": "rank_bm25", "faiss": "faiss-cpu", "spacy": "spacy",
    "sklearn": "scikit-learn", "pandas": "pandas", "numpy": "numpy",
    "matplotlib": "matplotlib", "seaborn": "seaborn", "gradio": "gradio",
    "yaml": "pyyaml", "tqdm": "tqdm", "pytest": "pytest",
    "ipykernel": "ipykernel", "huggingface_hub": "huggingface_hub",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Optional project configuration path to validate")
    parser.add_argument("--limit", type=int, help="Limit the number of package imports inspected")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    rows = [("Python", (3, 10) <= sys.version_info[:2] <= (3, 12), sys.version.split()[0])]
    if args.config:
        rows.append(("Config", args.config.is_file(), str(args.config)))
    modules = {}
    for module, distribution in list(PACKAGES.items())[:args.limit]:
        try:
            modules[module] = importlib.import_module(module)
            rows.append((distribution, True, importlib.metadata.version(distribution)))
        except Exception as exc:
            rows.append((distribution, False, str(exc)))
    try:
        spacy = modules.get("spacy") or importlib.import_module("spacy")
        spacy.load("en_core_web_sm")
        rows.append(("spaCy English model", True, "en_core_web_sm " + importlib.metadata.version("en-core-web-sm")))
    except Exception as exc:
        rows.append(("spaCy English model", False, str(exc)))
    try:
        torch = modules.get("torch") or importlib.import_module("torch")
        gpu = torch.cuda.is_available()
        device = torch.cuda.get_device_name(0) if gpu else "Optional; using CPU"
    except Exception as exc:
        gpu, device = False, f"Optional; {exc}"
    rows.append(("CUDA", gpu, device))
    free = shutil.disk_usage(Path.cwd()).free / 1024**3
    rows.append(("Free disk", free >= 10, f"{free:.1f} GiB (target: 10 GiB)"))
    try:
        import urllib.request

        with urllib.request.urlopen("https://huggingface.co/api/models?limit=1", timeout=10) as response:
            reachable = response.status == 200
        rows.append(("Hugging Face Hub", reachable, f"HTTP {response.status}"))
    except Exception as exc:
        rows.append(("Hugging Face Hub", False, str(exc)))
    print(f"{'Check':25} | Status | Details")
    print("-" * 62)
    for name, ok, details in rows:
        print(f"{name:25} | {'✅' if ok else '❌'}      | {details}")
    return int(any(not ok for name, ok, _ in rows if name != "CUDA"))


if __name__ == "__main__":
    raise SystemExit(main())
