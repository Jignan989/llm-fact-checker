from factcheck.data import Passage
from factcheck.numeric import find_conflict


def test_year_and_date_conflicts_require_matching_subject_and_event() -> None:
    claim = "The Delta Museum in Brussels was founded in 1998."
    evidence = Passage("The Delta Museum in Brussels was founded on 4 July 1989.", "Delta Museum", 0)
    assert find_conflict(claim, [evidence]).evidence == evidence
    matching = Passage("The Delta Museum in Brussels was founded in 1998.", "Delta Museum", 1)
    assert find_conflict(claim, [evidence, matching]) is None
    unrelated = Passage("The Ocean Museum in Boston opened in 1997.", "Ocean Museum", 0)
    assert find_conflict(claim, [unrelated]) is None
