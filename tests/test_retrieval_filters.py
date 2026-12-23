"""Merging the two kinds of search. What each finds is tested against the real thing: windows in
an embedded Chroma (test_retrieval_windows.py), words in PostgreSQL (test_db_passages.py)."""


def test_a_passage_both_searches_find_beats_one_either_ranks_first(retrieval_search):
    by_meaning = [(1, 0), (5, 2), (7, 0)]
    by_words = [(3, 1), (5, 2), (9, 4)]

    assert retrieval_search.fuse(by_meaning, by_words)[0][0] == (5, 2)


def test_every_passage_found_comes_back_once(retrieval_search):
    fused = retrieval_search.fuse([(1, 0), (2, 0)], [(2, 0), (3, 0)])

    assert sorted(p for p, _ in fused) == [(1, 0), (2, 0), (3, 0)]
    assert [score for _, score in fused] == sorted((score for _, score in fused), reverse=True)


def test_one_search_finding_nothing_leaves_the_others_order(retrieval_search):
    assert [p for p, _ in retrieval_search.fuse([(4, 0), (2, 0)], [])] == [(4, 0), (2, 0)]
