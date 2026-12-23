from typing import Any

import chromadb
from chromadb.errors import NotFoundError
from config import CHROMADB_URL
from sqlalchemy import text as sa_text
from vector_store import open_collection

# A passage is named by where it stands: (chapter number, its place in the chapter)
Passage = tuple[int, int]

# Passages each way of searching puts forward. Both lists are merged by rank, and what only
# one of them ranks this low hardly counts.
CANDIDATES = 60
# Chunks are indexed as windows the embedding model reads whole: it ignores text past 256
# tokens, about half of a 400-word chunk. A search ranks windows and returns the chunks they
# belong to, best first, each once. Measured (eval/experiments/chunk_windows.py), the answer
# was retrieved for 17 of 25 Hound fact questions instead of 12, and for 140 of 262 Shadow
# Slave questions instead of 110. A chunk has 2.7 windows, and several can match.
WINDOWS_PER_CHUNK = 4


# One client per process; per-request clients leak server-side connections
# (ChromaDB has a 1024-FD ulimit by default).
_client = None
_collections: dict = {}


def _get_client():
    global _client
    if _client is None:
        host = CHROMADB_URL.replace("http://", "").split(":")[0]
        port = int(CHROMADB_URL.split(":")[-1])
        _client = chromadb.HttpClient(host=host, port=port)
    return _client


def get_collection(collection_name: str):
    if collection_name not in _collections:
        _collections[collection_name] = open_collection(_get_client(), collection_name)
    return _collections[collection_name]


def search_passages(engine, novel_id: int, query: str, first: int, last: int,
                    n_results: int) -> list[dict[str, Any]]:
    """The passages of chapters `first` to `last` that best match a question, by its meaning and
    by its words. Neither is enough alone: vectors miss names and unusual words, and words miss a
    question put in the reader's own ones. On questions really asked while reading, both together
    found 59% of the evidence in 20 passages and vectors alone 42%; on questions reworded so that
    they share few words with the book, the two do equally well."""
    collection = get_collection(f"novel_{novel_id}")
    ranked = fuse(vector_hits(collection, query, first, last),
                  keyword_hits(engine, novel_id, query, first, last))[:n_results]
    found = _read(collection, [passage for passage, _ in ranked])
    return [{"text": found[passage][1], "chapter_number": passage[0],
             "chapter_title": found[passage][0], "relevance_score": round(score, 4)}
            for passage, score in ranked if passage in found]


def fuse(*rankings: list[Passage]) -> list[tuple[Passage, float]]:
    """Several rankings as one, by reciprocal rank: scores from different kinds of search do
    not compare, places do. 60 is the constant the method was published with."""
    scores: dict[Passage, float] = {}
    for ranking in rankings:
        for place, passage in enumerate(ranking, 1):
            scores[passage] = scores.get(passage, 0.0) + 1 / (60 + place)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def vector_hits(collection, query: str, first: int, last: int) -> list[Passage]:
    """Passages by how close their best window is to the question."""
    if collection.count() == 0:
        return []
    found = collection.query(
        query_texts=[query],
        n_results=CANDIDATES * WINDOWS_PER_CHUNK,
        where={"$and": [{"chapter_number": {"$gte": first}}, {"chapter_number": {"$lte": last}}]},
        include=["metadatas"],
    )
    windows = ((m["chapter_number"], m.get("chunk_index", 0)) for m in found["metadatas"][0])
    return list(dict.fromkeys(windows))[:CANDIDATES]


# Any word of the question counts, so the parser's "and" between words becomes "or". Words
# are reduced as English ones are ("fought" stays, "battles" is "battl"), names included.
_KEYWORDS = sa_text("""
    WITH question AS (
        SELECT to_tsquery('simple', string_agg(quote_literal(lexeme), ' | ')) AS words
        FROM unnest(to_tsvector('english', :query))
    )
    SELECT chapter_number, chunk_index FROM passages, question
    WHERE novel_id = :nid AND chapter_number BETWEEN :first AND :last
      AND passages.words @@ question.words
    ORDER BY ts_rank(passages.words, question.words, 1) DESC, chapter_number DESC, chunk_index
    LIMIT :limit
""")


def keyword_hits(engine, novel_id: int, query: str, first: int, last: int) -> list[Passage]:
    """Passages by the words they share with the question."""
    with engine.connect() as conn:
        return [(chapter, chunk) for chapter, chunk in conn.execute(_KEYWORDS, {
            "query": query, "nid": novel_id, "first": first, "last": last, "limit": CANDIDATES})]


def _read(collection, passages: list[Passage]) -> dict[Passage, tuple[str, str]]:
    """Title and text of whole chunks, put back together from their windows. A chunk stored
    before windows is its own single window. Their chapters are read whole and the chunks picked
    out here: asking Chroma for each (chapter, chunk) pair took most of a search's time."""
    if not passages:
        return {}
    got = collection.get(where={"chapter_number": {"$in": sorted({chapter for chapter, _ in passages})}},
                         include=["documents", "metadatas"])
    wanted = set(passages)
    windows: dict[Passage, list[tuple[int, str]]] = {}
    titles: dict[Passage, str] = {}
    for document, metadata in zip(got["documents"], got["metadatas"], strict=True):
        passage = (metadata["chapter_number"], metadata.get("chunk_index", 0))
        if passage in wanted:
            windows.setdefault(passage, []).append((metadata.get("window_index", 0), document))
            titles[passage] = metadata.get("chapter_title", "")
    return {p: (titles[p], " ".join(text for _, text in sorted(parts))) for p, parts in windows.items()}


def delete_collection(collection_name: str) -> str:
    """Delete a collection: "deleted", or "absent" when there was none. Any other failure
    raises. Both used to come back as False, so a deletion that failed looked like an empty
    slot, and a new novel reusing the id could inherit another novel's text."""
    _collections.pop(collection_name, None)
    try:
        _get_client().delete_collection(collection_name)
    except NotFoundError:
        return "absent"
    return "deleted"
