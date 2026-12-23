"""Search by words, against real PostgreSQL: written as chapters are ingested, read within the
reader's chapters."""

import pytest
from sqlalchemy import text

pytestmark = pytest.mark.db


@pytest.fixture
def book(ingestion_tasks, retrieval_search, db_engine, monkeypatch):
    """write(chapter, *passages) stores a chapter as ingestion does; find(question) searches."""
    monkeypatch.setattr(ingestion_tasks, "engine", db_engine)
    with db_engine.begin() as conn:
        conn.execute(text("INSERT INTO novels (id, title) VALUES (1, 'Main'), (2, 'Other')"))

    class Book:
        def write(self, chapter, *passages, novel=1):
            with db_engine.begin() as conn:
                ingestion_tasks._replace_passages(conn, novel, chapter, list(passages))

        def find(self, question, first=1, last=99, novel=1):
            return retrieval_search.keyword_hits(db_engine, novel, question, first, last)
    return Book()


def test_a_passage_is_found_by_any_word_of_the_question(book):
    book.write(1, "The gate stood open.", "Garcia drew the azure blade.")
    book.write(2, "They walked on in silence.")

    assert book.find("Who carries an azure sword?") == [(1, 1)]


def test_more_of_the_questions_words_rank_a_passage_higher(book):
    book.write(1, "The serpent slept.")
    book.write(2, "The azure serpent fought at the island, and the serpent bled.")
    book.write(3, "An island.")

    assert book.find("Where did the azure serpent fight?")[0] == (2, 0)


def test_words_match_in_any_form(book):
    book.write(4, "The battles had tired her, and she was fighting still.")

    assert book.find("battle fights") == [(4, 0)]


@pytest.mark.parametrize("first,last,found", [
    (1, 5, [5, 4, 3]), (1, 4, [4, 3]), (4, 5, [5, 4]), (1, 2, []), (6, 9, [])])
def test_only_the_chapters_asked_for_are_searched(book, first, last, found):
    for chapter in (3, 4, 5):
        book.write(chapter, "The serpent rose.")

    assert [chapter for chapter, _ in book.find("serpent", first, last)] == found


def test_another_novels_passages_are_never_found(book):
    book.write(1, "The serpent rose.", novel=2)

    assert book.find("serpent") == []
    assert book.find("serpent", novel=2) == [(1, 0)]


@pytest.mark.parametrize("question", ["", "?!", "who is the", "it's & | ! ( ) : * <-> 'quoted' \\"])
def test_a_question_with_no_words_to_search_finds_nothing(book, question):
    # stop words and the characters its query language is written in
    book.write(1, "The serpent rose.")

    assert book.find(question) == []


def test_writing_a_chapter_leaves_other_chapters_and_novels_alone(book):
    # vector search would still find what was lost, so nothing else would show it
    book.write(1, "The serpent rose.")
    book.write(2, "The serpent sank.")
    book.write(1, "The turtle rose.", novel=2)

    assert sorted(book.find("serpent")) == [(1, 0), (2, 0)]


def test_a_chapter_written_again_keeps_nothing_of_the_old_one(book):
    book.write(1, "The serpent rose.", "It was azure.", "Then it sank.")
    book.write(1, "The turtle rose.")

    assert book.find("serpent azure sank") == []
    assert book.find("turtle") == [(1, 0)]


def test_passages_can_be_filled_in_from_the_index(book, ingestion_tasks, db_engine, monkeypatch):
    # a novel ingested before the table existed has its text only as windows
    with db_engine.begin() as conn:
        conn.execute(text("INSERT INTO chapters (novel_id, chapter_number, ingestion_status) "
                          "VALUES (1, 1, 'complete'), (1, 2, 'complete'), (2, 1, 'complete')"))
    windows = {1: [(0, 0, "The serpent rose"), (0, 1, "from the river."), (1, 0, "It was azure.")],
               2: [(0, 0, "They fled.")]}
    monkeypatch.setattr(ingestion_tasks, "_chapter_windows", lambda novel, n: ("Title", windows[n]))

    for _ in range(2):
        assert ingestion_tasks.rebuild_passages(1) == {"novel_id": 1, "chapters": 2, "passages": 3}

    with db_engine.connect() as conn:
        assert conn.execute(text("SELECT chapter_number, chunk_index, body FROM passages "
                                 "ORDER BY 1, 2")).all() == [
            (1, 0, "The serpent rose from the river."), (1, 1, "It was azure."), (2, 0, "They fled.")]
