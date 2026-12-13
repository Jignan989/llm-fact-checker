import json
import zipfile

from factcheck.data import (
    LABELS, ClaimExample, build_wiki_subset, gold_passages, load_corpus, stratified_splits, title_key, write_corpus,
)


def test_split_is_disjoint_and_calibration_stays_fixed() -> None:
    samples = [ClaimExample(f"{label}-{i}", str(i), label) for label in LABELS for i in range(8)]
    test, cal = stratified_splits(samples, 10, 6, 42)
    larger, same_cal = stratified_splits(samples, 15, 6, 42)
    assert len(test) == 10 and len(cal) == 6
    assert not set(test) & set(cal)
    assert same_cal == cal and set(test).issubset(larger)


def test_wiki_corpus_keeps_annotated_passage_ids(tmp_path) -> None:
    archive = tmp_path / "wiki.zip"
    with zipfile.ZipFile(archive, "w") as pages:
        pages.writestr("__MACOSX/wiki-pages/._wiki-001.jsonl", "archive metadata")
        pages.writestr("wiki-pages/wiki-001.jsonl", "\n".join(
            json.dumps({"id": title, "lines": f"0\t{title}.\tlink\n5\tEvidence."})
            for title in ("Wanted_Page", "One", "Two", "Three")
        ))
    result, stats = build_wiki_subset(archive, {"Wanted_Page"}, 2, 42)
    assert stats["pages_with_passages"] == 3
    assert stats["missing_titles"] == []
    path = tmp_path / "subset.parquet"
    write_corpus(path, result)
    assert load_corpus(path) == result
    index = {(title_key(row.page_title), row.sent_id): row for row in result}
    example = ClaimExample("a", "claim", "SUPPORTED", ((("Wanted_Page", 5),),))
    assert gold_passages(example, index)[0].text == "Evidence."
