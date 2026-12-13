# LLM Fact Checker

A research pipeline for claim decomposition, evidence retrieval, and natural-language inference. Each claim is classified as SUPPORTED, REFUTED, or NEI (not enough information).

## Windows setup

Use Python 3.10–3.12. From the repository root in PowerShell:

    py -3.12 -m venv .venv
    . .\.venv\Scripts\Activate.ps1
    python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
    python -m pip install -r requirements-local.txt
    python -m pip install -e .
    python -m spacy download en_core_web_sm
    python scripts/check_env.py
    python -m pytest -q

Select the repository's .venv as the local Python interpreter in VS Code. CUDA is optional for the local CPU workflow.
