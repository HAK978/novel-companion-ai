"""How search is measured: what counts as finding the evidence, and how two runs are compared."""

import importlib.util

import pytest
from conftest import ROOT


@pytest.fixture(scope="module")
def run_search():
    spec = importlib.util.spec_from_file_location("run_search", ROOT / "eval" / "run_search.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


QUOTE = "The old man hid the brass key under the third stone by the gate."


@pytest.mark.parametrize("passage,found", [
    (f"It rained. {QUOTE} Then he left.", True),
    # copies of a book differ in quotes, dashes, spacing and case
    ("the old man hid the BRASS key \u2014under the third stone, by the gate", True),
    # cut between two passages, the one with half of it is enough
    ("It rained. The old man hid the brass key under the", True),
    ("under the third stone by the gate. Then he left.", True),
    ("The old man hid the brass key somewhere.", False),
    ("He hid the key by the gate.", False),
])
def test_a_quote_is_found_when_a_passage_holds_half_of_it(run_search, passage, found):
    assert run_search.holds(run_search.letters(passage), QUOTE) is found


def test_any_quote_finds_a_part_and_each_part_counts(run_search):
    item = {"parts": [{"quotes": ["He was the king.", "They crowned him at dawn."]},
                      {"quotes": ["She fled north over the ice."]}]}

    assert run_search.parts_found(item, [{"text": "They crowned him at dawn, and he wept."}]) == [
        True, False]


def row(id, found, asked="later", family="reworded"):
    return {"id": id, "family": family, "asked": asked, "chapter": 9, "found": found, "passages": 5}


def test_a_question_is_complete_when_every_part_is_found(run_search):
    [summary] = run_search.summarize([row("a", [True, True]), row("b", [True, False])])

    assert (summary["questions"], summary["complete"], summary["parts_found"]) == (2, 1, 0.75)


def test_runs_are_compared_question_by_question_within_a_family(run_search):
    before = [row(str(i), [i < 5]) for i in range(20)] + [row("g", [False], family="generated")]
    after = [row(str(i), [i < 4 or i > 10]) for i in range(20)] + [row("g", [True], family="generated")]

    changes = {c["family"]: c for c in run_search.compare(after, before)}

    assert (changes["reworded"]["gained"], changes["reworded"]["lost"]) == (9, 1)
    assert changes["reworded"]["p"] == pytest.approx(0.0215, abs=1e-4)  # 9 of 10 one way
    assert (changes["generated"]["gained"], changes["generated"]["p"]) == (1, 1.0)
