"""Load annotated claims and build bounded corpora from FEVER Wikipedia pages."""
from __future__ import annotations

import json
import logging
import random
import re
import unicodedata
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator
from urllib.parse import unquote

from tqdm.auto import tqdm

LOG = logging.getLogger(__name__)
LABELS = ("SUPPORTED", "REFUTED", "NEI")
LABEL_MAP = {
    "SUPPORTS": "SUPPORTED", "SUPPORTED": "SUPPORTED", "S": "SUPPORTED",
    "REFUTES": "REFUTED", "REFUTED": "REFUTED", "NOT ENOUGH INFO": "NEI",
    "NEI": "NEI", "NS": "NEI",
}
FEVER_HUB = "fever/fever"
FEVER_DIRECT = "https://fever.ai/download/fever/shared_task_dev.jsonl"
WIKI_URL = "https://fever.ai/download/fever/wiki-pages.zip"
FACTSCORE_URL = (
    "https://drive.usercontent.google.com/download?"
    "id=155exEdKs7R21gZF4G-x54-XN3qswBcPo&export=download&confirm=t"
)
MAX_DOWNLOAD = 2_000_000_000


@dataclass(frozen=True, slots=True)
class Passage:
    text: str
    page_title: str
    sent_id: int

    @property
    def key(self) -> tuple[str, int]:
        return self.page_title, self.sent_id


@dataclass(frozen=True, slots=True)
class ClaimExample:
    id: str
    claim: str
    label: str
    evidence_groups: tuple[tuple[tuple[str, int], ...], ...] = ()
    source_sentence: str = ""

    @property
    def gold_pages(self) -> set[str]:
        return {page for group in self.evidence_groups for page, _ in group}


@dataclass(frozen=True, slots=True)
class AnswerExample:
    id: str
    answer: str
    claims: tuple[ClaimExample, ...]
    topic: str = ""


def normalize_label(label: str) -> str:
    return LABEL_MAP[label.strip().upper().replace("_", " ")]


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def download(url: str, target: Path, max_bytes: int = MAX_DOWNLOAD) -> Path:
    """Keep a completed download only; enforce the transfer limit while streaming."""
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "factcheck/0.1"})
        with urllib.request.urlopen(request, timeout=90) as response:
            size = int(response.headers.get("Content-Length", "0"))
            if size > max_bytes:
                raise ValueError(f"{url} is {size:,} bytes; request approval before downloading it")
            written = 0
            with partial.open("wb") as output, tqdm(total=size or None, unit="B", unit_scale=True,
                                                   desc=target.name) as progress:
                while block := response.read(2**20):
                    written += len(block)
                    if written > max_bytes:
                        raise ValueError(f"{url} exceeds the approved {max_bytes:,}-byte limit")
                    output.write(block)
                    progress.update(len(block))
            if size and written != size:
                raise OSError(f"Incomplete download ({written:,} of {size:,} bytes)")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def _validate_fever(rows: Iterable[dict]) -> list[ClaimExample]:
    claims: dict[str, tuple[str, str]] = {}
    evidence: dict[str, dict[int, list[tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if not {"id", "claim", "label"}.issubset(row):
            raise ValueError("FEVER rows must contain id, claim, and label")
        claim_id = str(row["id"])
        claim = (row["claim"], normalize_label(row["label"]))
        if not isinstance(claim[0], str) or not claim[0].strip():
            raise ValueError(f"Empty FEVER claim {claim_id}")
        if claims.setdefault(claim_id, claim) != claim:
            raise ValueError(f"Inconsistent FEVER annotations for {claim_id}")
        if isinstance(row.get("evidence"), list):
            for index, group in enumerate(row["evidence"]):
                for _, _, title, sent_id in group:
                    if title and sent_id is not None and int(sent_id) >= 0:
                        evidence[claim_id][index].append((str(title), int(sent_id)))
        elif {"evidence_annotation_id", "evidence_wiki_url", "evidence_sentence_id"} <= row.keys():
            title, sent_id = row["evidence_wiki_url"], row["evidence_sentence_id"]
            if title and sent_id is not None and int(sent_id) >= 0:
                evidence[claim_id][int(row["evidence_annotation_id"])].append((str(title), int(sent_id)))
        else:
            raise ValueError("FEVER rows must preserve annotated page titles and sentence IDs")
    records = [
        ClaimExample(claim_id, claim, label,
                     tuple(dict.fromkeys(tuple(dict.fromkeys(group)) for group in evidence[claim_id].values())))
        for claim_id, (claim, label) in claims.items()
    ]
    if len(records) != 19_998 or set(Counter(row.label for row in records).values()) != {6_666}:
        raise ValueError("Expected the complete FEVER labelled shared-task dev split (6,666 per label)")
    if any(record.label != "NEI" and not record.evidence_groups for record in records):
        raise ValueError("At least one verifiable claim lacks annotated evidence")
    return sorted(records, key=lambda row: int(row.id))


def load_fever(cache_dir: Path) -> tuple[list[ClaimExample], str]:
    """Try the official HF script, a schema-compatible Parquet mirror, and the official JSONL."""
    from datasets import __version__, load_dataset

    path = cache_dir / "fever" / "shared_task_dev.jsonl"
    if path.exists():
        return _validate_fever(read_jsonl(path)), FEVER_DIRECT
    script_options = {"trust_remote_code": True} if int(__version__.split(".")[0]) < 4 else {}
    try:
        rows = load_dataset(FEVER_HUB, "v1.0", split="labelled_dev",
                            revision="27d53bdce2292e73fcd694a0ff0ef4cb641f5214", **script_options)
        return _validate_fever(rows), f"HF {FEVER_HUB}/v1.0/labelled_dev"
    except Exception as exc:
        LOG.warning("Official Hugging Face FEVER loader failed: %s", exc)
    # This mirror preserves the flat evidence fields. Only accept it if the
    # labelled development split passes the complete split and annotation checks.
    mirror = "rickpereira/FEVER"
    try:
        rows = load_dataset(mirror, split="labelled_dev")
        return _validate_fever(rows), f"HF {mirror}/labelled_dev"
    except Exception as exc:
        LOG.info("Parquet candidate could not provide the labelled dev split: %s", exc)
    return _validate_fever(read_jsonl(download(FEVER_DIRECT, path))), FEVER_DIRECT


def stratified_splits(
    records: list[ClaimExample], eval_size: int, calibration_size: int, seed: int
) -> tuple[list[ClaimExample], list[ClaimExample]]:
    """Produce disjoint splits with class counts differing by at most one.

    Calibration positions are reserved before selecting evaluation rows so that
    increasing an evaluation limit preserves the held-out set.
    """
    rng = random.Random(seed)
    groups = {label: sorted((row for row in records if row.label == label), key=lambda row: row.id)
              for label in LABELS}
    test, calibration = [], []
    for index, label in enumerate(LABELS):
        rows = groups[label]
        rng.shuffle(rows)
        test_n = eval_size // len(LABELS) + (index < eval_size % len(LABELS))
        cal_n = calibration_size // len(LABELS) + (index < calibration_size % len(LABELS))
        if test_n + cal_n > len(rows):
            raise ValueError(f"Too few {label} examples for the requested disjoint splits")
        calibration.extend(rows[:cal_n])
        test.extend(rows[cal_n:cal_n + test_n])
    rng.shuffle(calibration)
    rng.shuffle(test)
    return test, calibration


def wiki_archive(cache_dir: Path) -> Path:
    return download(WIKI_URL, cache_dir / "fever" / "wiki-pages.zip")


_WIKI_CODES = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]",
               "-LCB-": "{", "-RCB-": "}", "-COLON-": ":"}


def _wiki_text(text: str) -> str:
    for token, replacement in _WIKI_CODES.items():
        text = text.replace(token, replacement)
    return re.sub(r"\s+([,.!?:;)\]])|([(\[])\s+", lambda m: m[1] or m[2], text).strip()


def title_key(title: str) -> str:
    return unicodedata.normalize("NFD", _wiki_text(unquote(title).replace(" ", "_"))).casefold()


def _wiki_rows(archive: Path) -> Iterator[dict]:
    with zipfile.ZipFile(archive) as pages:
        members = sorted(name for name in pages.namelist() if re.search(r"(?:^|/)wiki-\d+\.jsonl$", name))
        if not members:
            raise ValueError(f"No wiki-*.jsonl members in {archive}")
        for member in tqdm(members, desc="Scanning FEVER Wikipedia shards", unit="shard"):
            with pages.open(member) as source:
                for line in source:
                    if line.strip():
                        yield json.loads(line)


def _page_passages(row: dict) -> Iterator[Passage]:
    for line in row["lines"].splitlines():
        fields = line.split("\t", 2)
        if len(fields) >= 2 and fields[0].isdigit() and fields[1].strip():
            yield Passage(_wiki_text(fields[1]), row["id"], int(fields[0]))


def build_wiki_subset(
    archive: Path, gold_titles: set[str], distractors: int, seed: int
) -> tuple[list[Passage], dict]:
    """Stream the archive and uniformly reservoir-sample non-required pages."""
    rng = random.Random(seed)
    requested = {title_key(title) for title in gold_titles}
    matched = {}
    reservoir = []
    population = 0
    for page in _wiki_rows(archive):
        key = title_key(page["id"])
        if key in requested:
            matched[key] = page
        elif distractors and page.get("lines"):
            population += 1
            if len(reservoir) < distractors:
                reservoir.append(page)
            else:
                slot = rng.randrange(population)
                if slot < distractors:
                    reservoir[slot] = page
    passages = [passage for page in sorted([*matched.values(), *reservoir], key=lambda r: r["id"])
                for passage in _page_passages(page)]
    represented = {title_key(passage.page_title) for passage in passages}
    return passages, {
        "required_pages": len(requested), "distractor_pages_sampled": len(reservoir),
        "pages_with_passages": len(represented), "passages": len(passages),
        "missing_titles": sorted(title for title in gold_titles if title_key(title) not in represented),
    }


def write_corpus(path: Path, passages: Iterable[Passage]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(passage) for passage in passages]
    schema = pa.schema([("text", pa.string()), ("page_title", pa.string()), ("sent_id", pa.int64())])
    temp = path.with_suffix(path.suffix + ".part")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), temp)
    temp.replace(path)


def load_corpus(path: str | Path) -> list[Passage]:
    import pyarrow.parquet as pq

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Evidence corpus {path} is missing; run scripts/build_wiki_subset.py")
    rows = [Passage(**row) for row in pq.read_table(path, columns=["text", "page_title", "sent_id"]).to_pylist()]
    if not rows or len({row.key for row in rows}) != len(rows):
        raise ValueError(f"{path} must have at least one passage and unique (page_title, sent_id) keys")
    return rows


def gold_passages(example: ClaimExample, index: dict[tuple[str, int], Passage]) -> list[Passage]:
    """Use the smallest complete annotated evidence group when possible."""
    groups = sorted(example.evidence_groups, key=len)
    for group in groups:
        keys = [(title_key(title), sent_id) for title, sent_id in group]
        if all(key in index for key in keys):
            return [index[key] for key in keys]
    if groups:
        raise ValueError(f"No complete annotated evidence group in the corpus for FEVER claim {example.id}")
    return []


def fetch_factscore(path: Path, cache_dir: Path) -> Path:
    """Extract only the three released, human-annotated biography JSONL files."""
    if path.is_file() or (path.is_dir() and any(path.glob("*.jsonl"))):
        return path
    bundle = download(FACTSCORE_URL, cache_dir / "factscore" / "data.zip")
    path.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        for name in ("InstructGPT.jsonl", "ChatGPT.jsonl", "PerplexityAI.jsonl"):
            temp = path / (name + ".part")
            temp.write_bytes(archive.read(f"data/labeled/{name}"))
            temp.replace(path / name)
    return path


def load_factscore(path: Path) -> list[AnswerExample]:
    """Map S to supported and NS to NEI; exclude irrelevant/unjudged atoms."""
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    records = []
    for file in files:
        for index, row in enumerate(read_jsonl(file)):
            answer_id = f"{file.stem}:{index}"
            claims = []
            for sentence in row.get("annotations") or []:
                for atom in sentence.get("human-atomic-facts") or []:
                    if atom["label"] in {"S", "NS"}:
                        claims.append(ClaimExample(
                            f"{answer_id}:{len(claims)}", atom["text"], normalize_label(atom["label"]),
                            source_sentence=sentence["text"],
                        ))
            if claims and row.get("output"):
                records.append(AnswerExample(answer_id, row["output"], tuple(claims), row.get("topic", "")))
    if not records:
        raise ValueError(f"No human-labeled FActScore answers in {path}")
    return records


def select_answers(rows: list[AnswerExample], limit: int | None, seed: int) -> list[AnswerExample]:
    """Select the same deterministic answer subset for corpus building and evaluation."""
    if limit is None:
        return rows
    if limit < 1:
        raise ValueError("Answer limit must be positive")
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:limit]


def load_custom(path: Path) -> list[AnswerExample]:
    """Join completed custom labels to the original answers by answer_id."""
    answer_file = path.with_name("answers.jsonl")
    originals = {row["answer_id"]: row["answer"] for row in read_jsonl(answer_file)} if answer_file.exists() else {}
    grouped = defaultdict(list)
    for row in read_jsonl(path):
        if not row.get("label"):
            continue
        answer_id = row["answer_id"]
        if row.get("answer"):
            originals[answer_id] = row["answer"]
        grouped[answer_id].append(ClaimExample(
            f"{answer_id}:{len(grouped[answer_id])}", row["claim"], normalize_label(row["label"]),
            source_sentence=row.get("source_sentence", ""),
        ))
    missing = grouped.keys() - originals.keys()
    if missing:
        raise ValueError(f"Original answer text missing for custom answer IDs: {', '.join(sorted(missing))}")
    if not grouped:
        raise ValueError(f"No hand-labeled custom claims in {path}; see data/custom/README.md")
    return [AnswerExample(key, originals[key], tuple(claims)) for key, claims in grouped.items()]
