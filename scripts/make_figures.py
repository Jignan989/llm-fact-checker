"""Produce publication tables, plots, and a Markdown summary from saved metrics."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from factcheck.config import load_config, parser_for


def fmt(number, decimals: int = 3) -> str:
    return "TODO" if number is None else f"{number:.{decimals}f}"


def interval(metrics: dict, name: str = "macro_f1") -> str:
    bounds = metrics.get("bootstrap_95", {}).get(name)
    return "TODO" if not bounds else f"{bounds[0]:.3f}–{bounds[1]:.3f}"


def table(rows: list[dict], title: str, folder: Path) -> str:
    if not rows:
        return f"## {title}\n\nTODO\n\n"
    frame = pd.DataFrame(rows)
    tag = title.split()[0].lower()
    frame.to_csv(folder / f"{tag}.csv", index=False)
    columns = " | ".join(frame.columns)
    separator = " | ".join("---" for _ in frame.columns)
    body = "\n".join("| " + " | ".join(str(cell).replace("|", r"\|") for cell in row) + " |"
                     for row in frame.itertuples(index=False, name=None))
    return f"## {title}\n\n| {columns} |\n| {separator} |\n{body}\n\n"


def save(name: str, output: Path, ylabel: str | None = None, limit: bool = True) -> None:
    if ylabel:
        plt.ylabel(ylabel)
    if ylabel and limit:
        plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(output / f"{name}.png", dpi=160)
    plt.close()


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--outputs", type=Path)
    parser.add_argument("--report", type=Path, help="Write a report draft with measured tables")
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    output = args.outputs or Path(config.output_dir)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="colorblind")
    files = sorted(output.glob("*/metrics.json"))[:args.limit]
    data = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    runs = {key: [row for row in data if row["experiment"] == key] for key in ("E1", "E2", "E3", "E4", "E5", "E6")}
    selection_file = output / "ablation_selection.json"
    chosen = json.loads(selection_file.read_text(encoding="utf-8")) if selection_file.exists() else {}
    if runs["E1"]:
        best = next((row for row in runs["E1"] if row["name"] == chosen.get("verifier_experiment")), runs["E1"][0])
        axes = sns.barplot(x=[row["name"][3:] for row in runs["E1"]], y=[row["macro_f1"] for row in runs["E1"]])
        axes.set(xlabel="Verifier", title="FEVER with annotated evidence")
        save("e1_verifiers", figures, "Macro-F1")
        matrix = pd.DataFrame(best["confusion_matrix"], columns=best["labels"], index=best["labels"])
        matrix.to_csv(figures / "e1_confusion.csv")
        axes = sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False)
        axes.set(xlabel="Predicted", ylabel="Gold", title=best["name"])
        save("e1_confusion", figures)
    recall = [{"Retriever": row["retriever"], "k": row["top_k"],
               "Page recall": row.get("page_recall_at_k", {}).get(str(row["top_k"])),
               "Macro-F1": row["macro_f1"], "95% CI": interval(row)} for row in runs["E2"]]
    if recall:
        for column, name in (("Page recall", "e2_recall"), ("Macro-F1", "e2_macro_f1")):
            sns.lineplot(data=pd.DataFrame(recall), x="k", y=column, hue="Retriever", marker="o")
            plt.xticks(sorted({row["k"] for row in recall}))
            save(name, figures, column)
    sweep = [{"Aggregation": row["aggregation"], "Threshold": point["threshold"], "Macro-F1": point["macro_f1"]}
             for row in runs["E3"] for point in row["calibration"]["threshold_sweep"]]
    if sweep:
        frame = pd.DataFrame(sweep)
        frame.to_csv(figures / "e3_calibration.csv", index=False)
        sns.lineplot(data=frame, x="Threshold", y="Macro-F1", hue="Aggregation", marker="o")
        plt.title("Held-out calibration split")
        save("e3_threshold", figures, "Macro-F1")
    timing = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("efficiency*.json"))]
    timing_rows = [{"Run": run["source"], "GPU": run["hardware"].get("gpu") or "CPU",
                    "Component": component, "ms per claim": round(value, 3)}
                   for run in timing for component, value in run["components"].items() if component != "total"]
    if timing_rows:
        plt.figure(figsize=(8, 4))
        sns.barplot(data=pd.DataFrame(timing_rows), x="Component", y="ms per claim", hue="Run")
        plt.xticks(rotation=20)
        save("e7_latency", figures, "ms per claim", limit=False)

    sections = {
        "E1 Verifier comparison": [{"Verifier": row["verifier"], "Macro-F1": fmt(row["macro_f1"]),
                                     "95% CI": interval(row), "Claims/s": fmt(row["claims_per_second"], 2),
                                     **{f"{label} P/R/F1": "/".join(fmt(stats[key]) for key in ("precision", "recall", "f1"))
                                        for label, stats in row["per_class"].items()}} for row in runs["E1"]],
        "E2 Retrieval ablation": recall,
        "E3 Aggregation": [{"Aggregation": row["aggregation"], "Chosen threshold": row["calibration"]["threshold"],
                            "Macro-F1": fmt(row["macro_f1"]), "95% CI": interval(row)} for row in runs["E3"]],
        "E4 Decomposition": [{"Data": row["benchmark"], "Decomposition": row["decomposition"],
                              "Hallucination P": fmt(row["hallucination"]["precision"]),
                              "Hallucination R": fmt(row["hallucination"]["recall"]),
                              "Hallucination F1": fmt(row["hallucination"]["f1"]),
                              "Hallucination 95% CI": "–".join(fmt(value) for value in row["hallucination_f1_95"]),
                              "Claims": row["generated_claims"], "Coverage": fmt(row["gold_claim_coverage"]),
                              "Partial catches": row["partial_hallucinations_caught"],
                              "Mixed sentences": row["mixed_source_sentences"]} for row in runs["E4"]],
        "E5 End to end": [{"Data": row["benchmark"], "Claim Macro-F1": fmt(row["macro_f1"]),
                           "95% CI": interval(row), "Answer Spearman": fmt(row["answer_spearman"]),
                           "Answers": row["answers"],
                           **{f"{label} P/R/F1": "/".join(fmt(stats[key]) for key in ("precision", "recall", "f1"))
                              for label, stats in row["per_class"].items()}} for row in runs["E5"]],
        "E6 Numeric check": [{"Numeric enabled": row["numeric"], "Numeric claims": row["numeric_subset"]["n"],
                              "Refuted F1": fmt(row["numeric_subset"]["per_class"]["REFUTED"]["f1"]),
                              "95% CI": interval(row["numeric_subset"], "refuted_f1")} for row in runs["E6"]],
        "E7 Efficiency": timing_rows,
    }
    rendered = "".join(table(rows, title, figures) for title, rows in sections.items())
    local = [row for row in data if row["name"] in {"local-fever-top1-20", "local-gold-20"}]
    if local:
        rendered += table([{"Run": row["name"], "Claims": row["n"], "Macro-F1": fmt(row["macro_f1"]),
                            "95% CI": interval(row), "Refuted F1": fmt(row["hallucination"]["f1"]),
                            "Page recall@1": ("N/A" if row["mode"] == "gold"
                                              else fmt(row["page_recall_at_k"].get("1")))}
                           for row in local], "Local CPU validation", figures)
    summary = "# Experiment results\n\n" + rendered
    (output / "results_summary.md").write_text(summary, encoding="utf-8")
    if args.report:
        template = Path("report/report_template.md").read_text(encoding="utf-8")
        start, end = template.index("## Results\n"), template.index("## Error Analysis\n")
        subsections = "\n".join("#" + line if line.startswith("## ") else line for line in rendered.split("\n"))
        body = template[:start] + "## Results\n\n" + subsections
        error_csv = output / "error_categories.csv"
        if error_csv.exists():
            reviewed = pd.read_csv(error_csv, keep_default_na=False)
            error_section = table(reviewed.to_dict("records"), "Error Analysis", figures)
            body += error_section + template[template.index("## Limitations", end):]
        else:
            body += template[end:]
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(body, encoding="utf-8")
    print(f"Saved summary and available tables to {output}")


if __name__ == "__main__":
    main()
