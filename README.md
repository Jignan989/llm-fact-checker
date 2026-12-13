# LLM Fact Checker

A research pipeline for claim decomposition, evidence retrieval, and natural-language inference. Each claim is classified as SUPPORTED, REFUTED, or NEI (not enough information).

## Windows setup

Use Python 3.10–3.12 and run the following commands from the repository root in PowerShell.

    py -3.12 -m venv .venv
    . .\.venv\Scripts\Activate.ps1
    python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
    python -m pip install -r requirements-local.txt
    python -m pip install -e .
    python -m spacy download en_core_web_sm
    python scripts/check_env.py
    python -m pytest -q

Select the repository's .venv as the local Python interpreter in VS Code. CUDA is optional for the local CPU workflow.


## Local runs

Run these commands from the repository root with the virtual environment active.

    $env:HF_HOME = Join-Path (Get-Location) 'data/hf-cache'
    python scripts/build_wiki_subset.py --config configs/dev.yaml
    python scripts/run_eval.py --config configs/dev.yaml --limit 20 --name local-fever-top1-20 --set calibration_size=12
    python -m app.demo --config configs/dev.yaml

The first run downloads the official FEVER Wikipedia archive (1.71 GB) and the selected models. Only the subset is indexed. Use python -m app.demo --example to print the Marie Curie example against the bundled passages. In the UI, paste an answer to check it directly, or enter a question to generate one. The answer-level score is the fraction of extracted claims labeled REFUTED. NEI means the selected evidence was insufficient. A score of 0% is possible even if all claims are NEI.

This command generates 50 answers and proposed claims for hand labeling.

    python scripts/generate.py --config configs/dev.yaml --limit 50

See [the labeling guide](data/custom/README.md). Build or supply a relevant evidence corpus for any custom benchmark.

## VS Code and Colab

Install the official [Google Colab extension](https://marketplace.visualstudio.com/items?itemName=Google.colab). Open [00_colab_setup.ipynb](notebooks/00_colab_setup.ipynb) and choose **Select Kernel → Colab → New Colab Server → GPU (T4)**. The extension may label the last step **New GPU runtime**. Sign in when prompted, then run the GPU check, clone/install/storage, and environment check cells in order. The setup clones this public GitHub repo on branch codex/main. For a private fork, set PRIVATE_REPO in the notebook and enter the read token via the hidden prompt.

| Notebook | Runs |
| --- | --- |
| [01 Verifier comparison](notebooks/01_verifier_comparison.ipynb) | E1, gold-evidence verifier comparison |
| [02 Retrieval and aggregation](notebooks/02_retrieval_ablation.ipynb) | E2 retrieval, E3 aggregation, E6 numeric check, E7 FEVER latency |
| [03 Decomposition and end to end](notebooks/03_decomposition_and_e2e.ipynb) | E4/E5 FActScore or custom evaluation, E7 end-to-end latency |
| [04 Error analysis](notebooks/04_error_analysis.ipynb) | Error sample, CSV tables, figures, report draft |

Use the same output location for every notebook so model selection, thresholds, and checkpoints carry forward. Drive writes directly to /content/drive/MyDrive/llm-fact-checker/outputs. If Drive mounting fails, enter a private Hugging Face dataset repo and a write token when prompted. Setup restores its checkpoints, and the evaluator mirrors new checkpoints during the run. The final fallback prints compact metrics in the notebook. That fallback preserves the summary only. With Drive or HF storage, rerun the same cell with identical settings after a reconnect. Evaluation resumes from the last complete FEVER block of 100 claims or the last saved block of complete answers. Do not run two kernels against the same experiment directory simultaneously.

The following commands run the same experiment stages from a GPU shell.

    python scripts/build_wiki_subset.py --config configs/full.yaml
    python scripts/run_ablations.py --config configs/full.yaml --stage verifiers
    python scripts/run_ablations.py --config configs/full.yaml --stage retrieval
    python scripts/build_wiki_subset.py --config configs/full.yaml --source factscore
    python scripts/run_ablations.py --config configs/full.yaml --stage answers
    python scripts/make_figures.py --config configs/full.yaml --report outputs/report_draft.md

Use repeatable --set key=value to override a config setting. Use --limit 20 for a small FEVER evaluation, and --answer-limit for a small answer-level grid. Use a distinct --name or --set output_dir=... for a new run with different settings. Each experiment saves config.yaml, predictions.jsonl, and metrics.json under its output directory. The figures command also writes outputs/results_summary.md.

## Data and evaluation

- **FEVER.** The loader tries the official Hugging Face FEVER 1.0 script and a flat Parquet mirror with evidence metadata. Datasets 4.8.5 rejects dataset scripts, and the tested mirror exposes train and test rather than labelled_dev. The local run used FEVER's original labeled shared-task development JSONL (19,998 claims, 6,666 per class). Evidence tuples retain page titles, original sentence IDs, and annotation groups. The corpus includes required pages for both disjoint samples plus 500 dev or 20,000 full distractors, uniformly drawn with reservoir sampling. [Hugging Face dataset](https://huggingface.co/datasets/fever/fever) · [Official release and Wikipedia dump](https://fever.ai/dataset/fever.html)
- **Gold evidence.** The verifier sees one complete annotation group for each verifiable claim. NEI has no annotated passage, so E1 supplies BM25 hard negatives for those rows. Recall@k counts verifiable claims with any gold page in the first k hits. Including gold pages in the corpus makes retrieval results conditional on corpus coverage.
- **FActScore.** The official archive contains human atomic labels for InstructGPT, ChatGPT, and PerplexityAI outputs. Setup downloads its 2.2 MB data.zip and extracts only the three data/labeled JSONL files. If Google Drive direct download fails, download data.zip from the authors' Drive link and put the three labeled files in data/factscore/. Set factscore_path to use another folder. The custom set is an independent alternative. [Official FActScore release](https://github.com/shmsw25/FActScore#download-the-data)
- **Metrics.** FEVER and custom hallucination detection use REFUTED as the positive class. FActScore's published S and NS labels represent supported and unsupported, so NS maps to NEI and both model REFUTED and NEI count as unsupported. For E4/E5, align generated claims to human atoms by source sentence or lexical overlap without consulting their labels. Unmatched gold claims reduce coverage and cannot count as detected hallucinations. Answer-level Spearman compares the human positive fraction with the predicted positive fraction across answers. Report bootstrap 95% intervals over claims for FEVER and whole answers for FActScore/custom data. Threshold and model selection use only the designated calibration claims.
- **Models.** Decomposition and question answering use Qwen 2.5 Instruct 0.5B on CPU and 1.5B for full runs. Retrieval uses BM25, BGE small with FAISS, reciprocal rank fusion, and optional MiniLM cross-encoder reranking. The verifier uses DeBERTa v3 small, RoBERTa-large MNLI, or DeBERTa v3 large. MiniCheck is optional and omitted from the three-way comparison because the pipeline requires explicit entailment, neutral, and contradiction scores. [Qwen dev model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) · [DeBERTa dev verifier](https://huggingface.co/cross-encoder/nli-deberta-v3-small)
- **Limitations.** FEVER's Wikipedia snapshot is from 2017. Newer facts and biography topics absent from that snapshot can reduce FActScore coverage. NLI probabilities are model scores. The numeric rule is conservative, and multi-sentence reasoning may fail when evidence must be combined. Lexical alignment can miss paraphrases. Review the suggested error categories using the saved source evidence before interpreting category counts.

## Results

The local CPU validation on 20 FEVER claims reached macro-F1 0.543 (95% bootstrap interval 0.305–0.744), REFUTED F1 0.667, and page recall@1 of 1.000 on 14 verifiable claims. The matching run with annotated evidence reached macro-F1 0.583 (95% interval 0.341–0.790) and REFUTED F1 0.750. These are development smoke runs.

| Experiment | Measures | Result |
| --- | --- | --- |
| E1 | Verifier macro-F1 with 95% CI | Pending Colab run |
| E2 | Page recall@k and downstream macro-F1 | Pending Colab run |
| E3 | Held-out threshold sweep and test macro-F1 | Pending Colab run |
| E4 | Hallucination P/R/F1, number of claims, mixed-sentence catches | Pending Colab run |
| E5 | Per-class P/R/F1 and answer-level Spearman | Pending Colab run |
| E6 | Refuted F1 on the numeric subset | Pending Colab run |
| E7 | GPU latency by component | Pending Colab run |
