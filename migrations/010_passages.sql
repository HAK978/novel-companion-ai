-- The text of each chapter, in the passages the model is given, so that a question can be
-- searched by its words as well as by its meaning. Vector search alone misses what a name or
-- an unusual word would find: on questions really asked while reading, the two together found
-- 59% of the evidence in 20 passages, vectors alone 42% (eval/run_search.py, 2026-12-22).
-- Ingestion writes a chapter's passages together with its record; for a novel ingested before
-- this table, rebuild_passages (services/ingestion/tasks.py) fills them in from its index.
CREATE TABLE passages (
    novel_id INTEGER NOT NULL REFERENCES novels(id) ON DELETE CASCADE,
    chapter_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    body TEXT NOT NULL,
    words TSVECTOR NOT NULL GENERATED ALWAYS AS (to_tsvector('english', body)) STORED,
    PRIMARY KEY (novel_id, chapter_number, chunk_index)
);

CREATE INDEX passages_words_idx ON passages USING gin (words);
