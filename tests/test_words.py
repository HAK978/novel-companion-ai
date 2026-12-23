"""Reducing words the same way where the word record is written (ingestion) and where text
is checked against it (retrieval): a mismatch would mean a name never matches its record."""

import pytest
from conftest import ROOT, load_module

COPIES = [ROOT / "services" / svc / "words.py" for svc in ("ingestion", "retrieval")]


@pytest.fixture(scope="module")
def words():
    return load_module("ingestion", "words.py", alias="ingestion_words")


def test_both_services_carry_identical_copies():
    assert COPIES[0].read_text() == COPIES[1].read_text()


@pytest.mark.parametrize("word,reduced", [
    ("Garcia", "garcia"),
    ("Baskervilles", "baskerville"),
    ("Baskerville's", "baskerville"),
    ("Memories", "memory"),
    ("'Tis", "tis"),
    ("Baskerville\u2019s", "baskerville"),
    ("Nephis", "nephi"),
    ("Nephis's", "nephi"),  # was "nephis": a name ending in s and its possessive were two words
    ("Xu's", "xu"),
    ("its", "its"),  # too short to be a plural
])
def test_plurals_and_possessives_fold(words, word, reduced):
    assert words.stem(word) == reduced


@pytest.mark.parametrize("text,word,uses", [
    ("Then Garcia met the hound, and Garcia ran.", "garcia", (2, 0)),
    ("They heard a hound. It was the Hound.", "hound", (1, 1)),
    # a capital that opens a sentence or a quotation, or shouts, says nothing
    ("Garcia ran. Garcia fell: \u201cGarcia!\u201d", "garcia", (0, 0)),
    ("They cried NO and no again.", "no", (0, 1)),
    # accents, curly apostrophes and two letters are as good as any
    ("It was Bj\u00f6rn, on Bj\u00f6rn\u2019s horse.", "bj\u00f6rn", (2, 0)),
    ("There was Xu.", "xu", (1, 0)),
])
def test_a_words_uses_as_a_name_and_in_lowercase_are_counted(words, text, word, uses):
    assert words.word_uses(text)[word] == uses


@pytest.mark.parametrize("name_uses,lowercase_uses,name", [
    (1, 0, True),
    (378, 1, True),   # one typo used to be enough to stop being a name
    (3, 1, True),
    (2, 1, False),
    (0, 0, False),    # only ever seen opening a sentence
    (40, 9000, False),
])
def test_a_name_is_written_as_one_far_more_often_than_not(words, name_uses, lowercase_uses, name):
    assert words.is_name(name_uses, lowercase_uses) is name


def test_what_could_be_a_name(words):
    text = "I'm told Mr. Xu, \u00c9lise, O'Brien and McCoy met a KAI. I\u2019d ask Dr. Garcia's wife."

    assert words.CAPITALIZED.findall(text) == [
        "Xu", "\u00c9lise", "O'Brien", "McCoy", "KAI", "Garcia's"]
