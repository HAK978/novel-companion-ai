"""The book's word record against real PostgreSQL: written as chapters are ingested, read to
find names a reader has not reached (in answers) and to flag summaries.

Passages only come from chapters a reader has read, but the model may know the book: at
chapter 14 of the Hound it called Stapleton's wife "Beryl Garcia", a name first used in
chapter 15.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

pytestmark = pytest.mark.db


@pytest.fixture
def book(ingestion_tasks, db_engine, monkeypatch):
    """Novel 1; record(chapter, text) stores a chapter's words as ingestion does."""
    monkeypatch.setattr(ingestion_tasks, "engine", db_engine)
    with db_engine.begin() as conn:
        conn.execute(text("INSERT INTO novels (id, title) VALUES (1, 'Main')"))

    def record(chapter, words):
        with db_engine.connect() as conn:
            ingestion_tasks._record_words(conn, 1, chapter, words)
            conn.commit()

    def stored():
        with db_engine.connect() as conn:
            return {w: (first, names, lowercase) for w, first, names, lowercase in conn.execute(text(
                "SELECT word, first_chapter, name_uses, lowercase_uses FROM book_words"))}

    record.stored = stored
    return record


def test_each_word_keeps_the_chapter_it_first_appears_in(book):
    # chapters arrive in any order, and again on re-ingestion
    book(15, "Beryl Garcia of Costa Rica.")
    book(7, "Miss Beryl walked on the moor.")
    book(15, "Beryl Garcia of Costa Rica.")

    stored = book.stored()
    assert [stored[w][0] for w in ("beryl", "garcia", "moor")] == [7, 15, 7]


def test_uses_add_up_over_the_chapters(book):
    book(3, "The Hound howled, and the Hound came.")
    book(9, "It was a hound.")

    assert book.stored()["hound"] == (3, 2, 1)


@pytest.fixture
def check(retrieval_main, db_engine, book, monkeypatch):
    """The text as a reader at `chapter` gets it back, and how many names were taken out."""
    monkeypatch.setattr(retrieval_main, "engine", db_engine)
    client = TestClient(retrieval_main.app)
    book(1, "she was his wife and she came home at the end")  # ordinary words, early on
    book(7, "Miss Beryl Stapleton lived at Merripit House.")
    book(15, "She was Beryl Garcia, of Costa Rica.")
    book(16, "The Moor was quiet.")
    book(20, "out on the moor")

    def withhold(text, chapter=14, ignore=""):
        body = client.post("/withhold-unread-names", json={
            "novel_id": 1, "current_chapter": chapter, "text": text, "ignore": ignore}).json()
        return body["text"], body["withheld"]
    return withhold


def test_names_first_used_after_the_readers_chapter_are_taken_out(check):
    assert check("She is his wife, Beryl Garcia. She came from Costa Rica. Sad.") == (
        "She is his wife, Beryl. Sad.", 3)


def test_names_the_reader_has_reached_stay(check):
    text = "She is Beryl Garcia, of Costa Rica."
    assert check(text, chapter=15) == (text, 0)


def test_the_readers_own_words_stay(check):
    text = "Garcia is not in what you've read."
    assert check(text, ignore="Who is garcia?") == (text, 0)


def test_words_the_book_mostly_writes_in_lowercase_are_not_names(check):
    # first used capitalized in chapter 16 ("The Moor"), but an ordinary word
    assert check("The Moor was dark.", chapter=3) == ("The Moor was dark.", 0)


def test_names_the_book_never_uses_are_not_this_checks_business(check):
    # invented names are a different failure, flagged in summaries
    assert check("Sebastian fled.") == ("Sebastian fled.", 0)


@pytest.mark.parametrize("text", ["Sunny is exploring the Underworld. Beryl waits.",
                                  "Underworld is its name. Beryl waits."])
def test_a_name_is_withheld_though_the_book_once_writes_it_in_lowercase(check, book, text):
    # chapter 33's summary said "exploring the Underworld", first in the book at chapter 250
    # and in lowercase at 254; and one lowercase typo switched the check off for a character
    book(250, "They saw the Underworld. It was the Underworld, the true Underworld.")
    book(254, "deep in the underworld")

    assert check(text, chapter=35) == ("Beryl waits.", 1)
    assert check(text, chapter=260) == (text, 0)


@pytest.mark.parametrize("name", ["Xu", "Bj\u00f6rn", "O'Brien", "McCoy"])
def test_short_accented_and_joined_names_are_withheld(check, book, name):
    book(20, f"Then came {name}.")

    assert check(f"The thief is {name}. Beryl waits.") == ("Beryl waits.", 1)
    assert check(f"The thief is {name}. Beryl waits.", chapter=20)[1] == 0


@pytest.mark.parametrize("name", ["Nephis", "Xu", "Garth"])
def test_a_possessive_is_the_same_name(check, book, name):
    # a possessive the book only uses later must not hide someone the reader knows, nor one it
    # never uses let through someone they do not
    book(16, f"They met {name}.")
    book(18, f"It was {name}'s sword.")
    text = f"He took {name}'s sword. Beryl waits."

    assert check(text, chapter=15) == ("Beryl waits.", 1)
    assert check(text, chapter=16) == (text, 0)


def test_an_apology_is_not_a_name(check, book):
    # "I'd" is never in lowercase, and Shadow Slave first says it in chapter 37
    book(37, "He said I'd go, and Mr. Beryl said I'd stay.")
    text = "I'd say Mr. Beryl is not in what you've read."

    assert check(text) == (text, 0)


def test_the_books_title_is_known_to_every_reader(check, book, db_engine):
    with db_engine.begin() as conn:
        conn.execute(text("UPDATE novels SET title = 'The Hound of the Baskervilles' WHERE id = 1"))
    book(2, "the Baskervilles of Baskerville Hall")
    summary = "In chapter 1 of The Hound of the Baskervilles, Holmes waits."

    assert check(summary, chapter=1) == (summary, 0)


def test_summaries_are_flagged_against_the_book_so_far(ingestion_tasks, book):
    book(1, "Sunny waited by the gate.")
    book(3, "Nephis arrived.")
    first = ingestion_tasks._first_chapters(1, ["Sunny", "Nephis", "Mordret"])

    summary = "In chapter 2, Sunny meets Nephis and Mordret."
    assert ingestion_tasks._unverified_names(summary, first, 2) == ["Mordret", "Nephis"]
    assert ingestion_tasks._unverified_names(summary, first, 3) == ["Mordret"]


def test_the_record_can_be_rebuilt_from_indexed_chapters(ingestion_tasks, book, db_engine,
                                                        monkeypatch):
    # novels ingested before the record existed
    with db_engine.begin() as conn:
        for n in (1, 2):
            conn.execute(text("INSERT INTO chapters (novel_id, chapter_number, title, "
                              "ingestion_status) VALUES (1, :n, :t, 'complete')"),
                         {"n": n, "t": f"Chapter {n}"})
    texts = {1: "Sunny waited.", 2: "Nephis arrived."}
    monkeypatch.setattr(ingestion_tasks, "_chapter_text",
                        lambda novel_id, n: (f"Chapter {n}", texts[n]))

    book(9, "Garcia, from a chapter since taken out")

    for _ in range(2):  # counted afresh each time, not on top of what was there
        assert ingestion_tasks.rebuild_word_index(1) == {"novel_id": 1, "chapters": 2}
        stored = book.stored()
        # (the record keys words by their reduced form: "Nephis" is "nephi", like a plural)
        assert stored["sunny"] == (1, 1, 0) and stored["nephi"] == (2, 1, 0)
        assert stored["chapter"][0] == 1  # titles count: the reader sees them
        assert "garcia" not in stored
