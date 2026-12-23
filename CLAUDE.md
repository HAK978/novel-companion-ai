# Novel Companion AI — working notes

Spoiler-aware reading companion for long web novels, built as FastAPI microservices:
Celery/Redis ingestion into vector embeddings, a summary of every chapter written in the
background, and Q&A and recaps backed by RAG scoped to the reader's progress. Character
extraction exists but is off by default, so the PostgreSQL character graph is empty and
character questions are answered through search.

## Architecture

- **Gateway** (8000) — `services/gateway/main.py`. Single entry point, routes via
  httpx.AsyncClient, CORS enabled. Endpoints: /novels CRUD, /ingest, /ingest/from-source,
  /query, /passages (what /query would answer from, without the model), /characters/list,
  /characters/{name}, /summarize, /catch-me-up, /progress,
  /health (aggregated). Answers and range summaries go through `_generate_checked`, which
  has retrieval take out names the reader has not reached; /query reports `spoiler_check`
  ("withheld" or "clean"), never the names. Asking the model to rewrite without them was
  tried first and dropped: it kept the name in 5 of 12 tries and complying rewrites got
  worse. /summarize and /catch-me-up read the stored summary of every chapter in the range,
  in order, when all exist: the last 60 of a wider range, and the recap says so
  (`_chapter_summaries`, `RECAP_FROM_SUMMARIES_MAX`); otherwise they search within the range,
  and say that too. /query reads two things from a question,
  separately: the chapters it is about (`_question_scope`: "chapter 12", "chapters 3 to 5",
  "up to / before / since / around chapter 20", "the last couple of chapters" = 2, "few" = 3,
  "recently" = the last 10, "so far" = all read) and whether it asks for a recap (`_is_recap`:
  "catch me up", "what happened in the last 3 chapters?", not "what happened to Sunny's sword?"
  or "summarize what we know about Nephis"). "As of chapter 3" and "up to chapter 3" make a
  snapshot: the model and the name check are told chapter 3 too, not the reader's chapter. Recaps read the summaries of their
  chapters (search has no sense of time: at chapter 1291 it offered chapters 527 and 398 as
  "the last few"); specific questions search the book's own passages within the scope
  (`min_chapter` and a ceiling), since summaries get who-did-what wrong. A recap wider than 60
  chapters reads the last 60 and the answer says so (`_recap_note`), as does a recap whose
  summaries are missing (it then searches within its scope); a chapter past the reader is
  refused before any search. One keyword used to decide scope and evidence together: "so far"
  meant the last 10 chapters and "the last 100" silently became 60 (Codex's second audit,
  `handoff/2026-10-26-codex-design-audit.md`). Summaries pass through the name check before
  they reach the model or `sources` (`_withheld_summaries`). /query reports `source` ("chapter
  summaries" or "passages") and `scope`; /summarize reports `source` and `covered`.
  Downstream failures are errors, never empty results (`_check`; proxies relay the status with
  `_relay`), and a novel is created only when retrieval reports its collection "deleted" or
  "absent": a failed deletion used to be accepted, so a reused id could inherit another
  novel's text.
- **Ingestion** (8001) — `services/ingestion/`. Celery tasks (`tasks.py`, core logic in
  `_process_chapter()`): clean HTML → chunk (~400 words, sentence-boundary, `chunking.py`)
  → split each chunk into windows of ≤170 words and ≤256 tokens (`split_windows` with
  `_window_fits`, the model's own tokenizer; lossless) → embed the windows
  (all-MiniLM-L6-v2, Chroma's ONNX build; bulk ingests embed 32 chapters per call in
  `_ingest_chapters()`) → store the windows in ChromaDB (`chunk_index`, `window_index`) →
  the chapter's words in `book_words` (where each word first appears, and how often it is used
  as a name and in lowercase; `words.py`) and its chunks in `passages` → chapter record in
  PostgreSQL → optional entity extraction via generation service. Source adapters in
  `adapters/` (local_json handles nested dirs via rglob, epub). Chapter summaries: the
  `summary-worker` (Celery queue `summaries`) writes one per chapter through generation's
  `/chapter-summary`, up to the furthest reader + `SUMMARY_LOOKAHEAD` (100), newest first back
  from the reader, then ahead. Scheduled as soon as an ingest has indexed the reader's chapter,
  again when it ends, and on every progress update (`POST /summaries`, `GET /summaries/{novel_id}`).
- **Retrieval** (8002) — `services/retrieval/`. Two searches merged by rank (`search.py`,
  reciprocal rank fusion): by meaning, ChromaDB over windows, each standing for the whole chunk
  it belongs to; and by words, PostgreSQL full-text search over the same chunks (`passages`).
  Both only within `min_chapter` to `current_chapter`. The gateway asks for 20 passages
  (`PASSAGES`), as many as fit the model's context. Character lookup from PostgreSQL. `/withhold-unread-names`:
  takes out of a text the names the book first uses after the reader's chapter (from
  `book_words`), ignoring the reader's own words and the book's title. A name is a word the book
  uses as one at least 3 times as often as in lowercase (`words.is_name`). `names.py`: from a
  longer name when a name is left ("his wife, Beryl Garcia" → "his wife, Beryl"), otherwise the
  whole sentence.
- **Generation** (8003) — `services/generation/`. One OpenAI-compatible client
  (`llm_client.py`) configured by `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`; the default
  is the compose `vllm` service (`http://vllm:8000/v1`, host port 8004) serving
  Ministral-3-8B-Instruct-2512 (FP8 weights; see Gotchas for why). No GPU code: an
  unreachable endpoint is a 502 and `/health` says degraded. Answers send spoiler rules as a
  system message plus the reader's chapter. A request with `recap_words` is a recap: the
  prompt swaps the answer's brevity rule for one about covering the chapters in order.
  Answers and chapter summaries come back as plain text (`_plain_text` takes out the Markdown
  the model writes anyway). `ANSWER_CITATIONS=1` asks answers to cite their passages ("[2]"),
  measured and left off (see Gotchas). Endpoints: /generate, /extract-entities,
  /chapter-summary, /models, /health.
- **MCP** — `services/mcp/server.py`, 8 tools over stdio. Spoiler rule enforced
  server-side: content tools resolve stored progress and clamp requested chapters to it.
- **Frontend** (3000) — `frontend/`, Next.js + TypeScript + Tailwind.
- **Compose** — docker-compose.yml runs everything: PostgreSQL 16 (5432), Redis 7 (6379),
  ChromaDB (host 8005 → container 8000), a one-shot `migrate` job, the four services, the
  Celery ingestion and summary workers, the frontend, and vLLM under the `gpu` profile. Ports bind 127.0.0.1 only.
  docker-compose.ci.yml swaps vLLM for a stub model (`tests/stub_llm/`) for e2e runs.

## Database

PostgreSQL `novel_companion`. Migrations in `migrations/`. Tables: novels, chapters,
characters (unique on (novel_id, name)), character_aliases, character_relationships, character_mentions,
chapter_summaries (one per chapter), range_summaries (cache of /summarize answers),
book_words (where each word first appears), passages (each chapter's text in chunks, with its
search words), reading_progress,
search_history. All scoped by novel_id.
Each novel gets its own ChromaDB collection (`novel_{id}`).

## Operations

- **Start everything:** `docker compose up -d` (all but the model); after code changes
  `docker compose up -d --build`. The model: `scripts/start_vllm.sh` (idle GPU, ~2 min to
  healthy); `docker compose stop vllm` releases the GPU, only from this directory: from another it
  fails, and a script that hid the error left the model running. Check with `docker ps`. Never leave
  it running unattended.
  It takes `VLLM_GPU_MEMORY` of the card (0.45 by default: 10 GB of weights and ~86k tokens
  of cache); a larger model needs more (Nemo 12B ran at 0.65).
- **Database state:** `docker compose run --rm migrate python scripts/migrate.py --status`.
- **Chapter summaries:** need the model served; tasks retry every 5 min while it is not.
  Extend or backfill: `curl -X POST localhost:8001/summaries -H 'content-type: application/json'
  -d '{"novel_id": N}'` (add `"up_to": M` to go further). ~0.7 s per chapter with 16 model calls
  in flight (`SUMMARY_PARALLEL`; 8 was ~2.4 s). After changing the name check:
  `docker compose exec ingestion python -c "from tasks import recheck_summary_flags as r; print(r(N))"`.
  A novel ingested before migration 010 needs `rebuild_passages(N)` (45 s for Shadow Slave), or
  it is only searched by meaning.
  After changing how words are read (`words.py`), or for a novel ingested before migration 009,
  run `rebuild_word_index(N)` the same way (from its indexed chapters; about 35 s for Shadow
  Slave), then a recheck.
- **Bulk ingest:** POST /ingest/from-source with `extract_entities: false` (default) and a
  `source_path` under `/novels` (host `NOVEL_DATA_DIR`). ~0.22 s/chapter: Shadow Slave's 3,026
  chapters in 11 min (31 min on 2026-10-27 with the machine fully loaded; chapter 476 is empty
  in the source, so 3,025 are stored) (whole chunks before windows took ~0.12 s; embedding one chapter per call,
  ~0.18 s). Chapters are searchable as they land; the task's progress meta has
  `searchable_up_to`, which the web UI shows. Extraction ~20s/chapter.
- **End-to-end tests:** run in a separate project so the dev data stays out:
  `NOVEL_DATA_DIR=<dir> docker compose -p novel-e2e -f docker-compose.yml -f docker-compose.ci.yml up -d --build --wait`,
  then `RUN_INTEGRATION=1 NOVEL_DATA_DIR=<dir> pytest -m integration` (stop the dev stack
  first: same ports). Tear down with `down`, then `docker volume rm novel-e2e_...` by name.

## Gotchas — do not regress

- **Schema changes only through `scripts/migrate.py`**, which records each file in
  `schema_migrations`. There is no docker-entrypoint initdb mount: it ran files once, recorded
  nothing, and is how migration 003 sat unapplied. `--baseline FILE` only records history.
- **Embedding model is pinned** in `services/{ingestion,retrieval}/vector_store.py` (identical
  copies; a test fails if they drift). Changing models means a new collection plus
  re-ingestion. Collections created before pinning are labelled `"default"` and must go
  through `scripts/migrate_embeddings.py` (copies vectors, no re-embedding). Pinned
  collections measure cosine distance, so `relevance_score` is cosine similarity.
- **Re-ingestion upserts then prunes** (`tasks.py` `_replace_chapter_chunks`). Chroma's `add()`
  silently skips existing ids, so plain `add()` would keep stale text.
- **Character graph is order-independent and reveal-aware.** Chapters may be processed in any
  order: first_appearance / alias first_chapter / relationship first_chapter keep the
  earliest chapter, and a character's description comes from its earliest chapter. Aliases
  live in `character_aliases` with their reveal chapter; reads filter on it for both
  matching and display.
- **`current_chapter` is required** on every character endpoint and on /summarize (it
  defaulted to 9999, and to the end of the range asked for: the filter failed open). **`novel_id` is required** end to end and NOT NULL in every table.
- **Frontend state belongs to one novel and position.** Ask is keyed by novel and hides
  answers asked at a later chapter after a rewind; Summary is keyed by novel and chapter; the
  progress form is keyed by novel and saved chapter and cannot save before the novel's
  progress has loaded. One shared input carried a novel's chapter to the next, and Save wrote
  it there. Fetches check `resp.ok`: errors used to show as answers or successful saves.
- **The two promises are tested through the whole app** (`tests/test_promises.py`, db tier):
  nothing past the reader's chapter reaches them or the model, and nothing crosses from one novel
  to another. The services run in one process on real PostgreSQL and Chroma, with two novels whose
  every text carries a mark of its novel and chapter. Add a case for any new endpoint that reads the
  book; a new table with a `novel_id` fails the delete test until the library has rows in it. The
  unit tests fake the database, so their SQL never runs: moving the spoiler limit by one chapter
  went unnoticed in 15 of 25 places, and a delete that emptied every novel passed them and the
  end-to-end tests. Write a leak found and not yet fixed there as an `xfail(strict)` test.
- **No blocking calls in `async def` handlers** (`tests/test_event_loop.py` enforces this):
  use plain `def` handlers or `run_in_threadpool`.
- **Chapter numbers are reading order** and the spoiler filter trusts them. The JSON adapter
  sorts numerically ("2" before "10"), prefers `serial`, and rejects duplicate numbers.
- ChromaDB clients are cached per process; per-request clients leak server FDs.
- Chroma volume mounts at `/data`, ulimit nofile 65536, healthcheck uses bash /dev/tcp.
- Range queries (`/summarize`, `/catch-me-up`) that fall back to search pass `min_chapter`;
  context chunks are labelled `[Chapter N: title]`. Their cache (`range_summaries`) is keyed
  by (novel_id, start, end) and outlives changes to how recaps are made: clear the table
  after changing that, or old recaps keep being served. `use_cache: false` (what the
  evaluation sends) neither reads nor writes it.
- **Recaps get their own length.** `_recap_length` asks for ~35 words a chapter and allows
  about four times that in tokens: both models wrote 1-3x what they were asked (Nemo 0.8-3.9x,
  Ministral 1.0-3.1x on the Hound recaps), and under the answer cap (800) an 11-chapter recap
  was cut off before its last chapters in 3 of 3 runs. /summarize, /catch-me-up and /query
  recaps all send it as `recap_words` with its token cap (/query recaps used to go out as
  answers). Untested: a 60-chapter recap asks for 900 words, and a 3x overshoot would pass the
  3,000-token cap. An answer stopped by the token limit is trimmed to its last full sentence.
- **The prompt is part of the spoiler defense.** A model may know a famous book: at chapter
  5 of the Hound it named the culprit from memory 7/20 times until the rules went into the
  system message (0/40 on those four questions; on a wider set it still hints at later plot
  points, as the 2026-10-10 runs found). Keep `system_prompt()` in `llm_client.py`.
- **EPUB chapters come from the spine plus the table of contents**, front and back matter
  dropped by title, Project Gutenberg boilerplate clipped at its START/END markers. Entries
  under 100 words (title pages) are dropped unless titled as a chapter or prologue/epilogue:
  a dropped short chapter renumbered every chapter after it, so a reader at chapter 2 got 3.
- Never `pgrep -f`/`pkill -f` a pattern containing literal text from your own command (it
  matches the shell running it and kills it, exit 144). Use a bracket: `800[3]`, `vll[m]`.
- In `tasks.py`, SQLAlchemy `text` is imported as `sa_text` to avoid shadowing.
- **Never `docker compose down -v` on the dev project:** its volumes hold the ingested novels
  (pg_dump backups live in `backups/`).
- **Containers cannot reach the host here** (a firewall drops container-to-host traffic), so
  the model runs as the compose `vllm` service, never a host process via host.docker.internal.
- Dockerfiles copy code with `--chmod=755`: the host umask (007) makes files 660, unreadable
  to the containers' non-root user.
- The worker and vLLM run as `HOST_UID:HOST_GID` (read mounted novels; cache files stay the
  user's). That UID has no passwd entry, so vLLM needs `USER` set (`getpass.getuser()`), and
  its cache mounts at `/vllm-cache`: a mount under `/tmp/.cache` made Docker create that
  directory as root and FlashInfer could not write beside it.
- **No function-level imports of local modules in Celery tasks:** Celery puts the working
  directory on `sys.path` only while importing the app. The host worker hid this because
  `~/.bashrc` builds PYTHONPATH with a trailing `:` (an empty entry means the current directory).
- Requirements are lockfiles: edit `requirements.in`, then `uv pip compile requirements.in
  -o requirements.txt --python-version 3.12 --python-platform x86_64-manylinux_2_28`.
- Chroma is pinned by digest: the tag `1.0.0` names a different image than the one that wrote
  the data.
- vLLM has `restart: "no"`: on shared GPUs it must not reclaim a GPU after a reboot.
- **`chapter_summaries` is per chapter; `range_summaries` caches /summarize answers** (it was
  named chapter_summaries until migration 006). Bump `SUMMARY_PROMPT_VERSION` in
  `llm_client.py` whenever the summary prompt changes: scheduling then rewrites older ones.
- Keep `summary-worker` at concurrency 1: each task already has `SUMMARY_PARALLEL` model calls
  in flight, and two tasks could summarize the same chapters. Chapters waiting for a summary
  are tracked in Redis (`summaries:pending:<novel>`) so repeated scheduling adds no duplicates.
- Summaries record names the book has not used by their chapter, or never uses
  (`unverified_names`, checked against `book_words`): additions from the model's memory of
  the book. Heading words ("Chapter 12 Summary (Part 1 of 2)") and sentence-opening words are
  ignored. Shadow Slave 1-1391: 6 of 1,390 flagged, one real leak (chapter 33's summary used
  "Underworld", first in the book at chapter 250), four words the book never uses
  ("Cassandra", "Fawkes", "Sightless", "Transcender"), and "Antarctic" against the text's
  "Antarctica". Hound: 3 of 15, an invented name (chapter 11 calls Mr. Frankland "Captain John
  Sebastian Morland Frankland"), the book's title in chapter 1's summary, "Inspector" for
  Lestrade. (Checked against each chapter alone it was 33 and 6: names from earlier chapters.)
- **Name check limits.** `book_words` keys words by `words.stem`, identical copies in
  ingestion and retrieval (tests/test_words.py fails on drift); names ending in s reduce too
  ("Nephis" → "nephi"), harmlessly, since both sides reduce alike. Measured: on the Hound's
  chapter-14 question the model added "Garcia" in 7 of 24 answers; all were withheld, and 141
  evaluated answers named no one the reader had not met (3 had, before). A name used to be a word
  never written in lowercase, which one typo in 3,000 chapters undid, and names of two letters or
  with accents were never looked at. Under the 3-to-1 rule the later names caught at chapter 50,
  600 and 1291 of Shadow Slave went from 63, 68 and 69% to 97, 93 and 85% (names used 60+ times),
  and it takes out nothing more: 2 words in 1,405 stored summaries, and in 1,741 stored Hound
  answers the same 3 "Garcia". Any ratio from 1 to 20 gives the same. Tried and dropped: taking out
  every capitalized word first used later (95 more words from those answers, mostly "Passage"), and
  dating a name from its first use as a name (removed "Nephis" in the chapter that introduces her).
  Still through: a name that is also a word the reader has met in lowercase, and a hint without a
  name (at chapter 11, "the brother, Rodger" hints at Stapleton's identity; Rodger is named in
  chapter 2).
- **Chapter summaries get who-did-what wrong about 1 time in 5.** Read against their chapters:
  Shadow Slave 19 of 25 accurate, the 5 wrong ones mostly crediting an event to the wrong
  character; the Hound has the same errors. Use them for recaps and for finding where something
  happened, not as the only source for a specific answer. Long chapters are summarized in
  sections of at most 2,500 words: in one pass, 3,500-word chapters lost their endings.
- **Chunks are searched through windows.** all-MiniLM-L6-v2 reads the first 256 tokens of a
  text and ignores the rest: 400-word chunks (~500 tokens) left ~46% of the book invisible to
  search. Each chunk is stored as windows of ≤170 words, which fit 256 tokens in 99.8% of
  cases (47 of Shadow Slave's 28,751 windows ran over, to 368 tokens: names and curly quotes
  take extra tokens), so a window the model's tokenizer says does not fit is split again;
  a search ranks windows and returns whole chunks. Measured (eval/experiments/chunk_windows.py):
  the answer was retrieved for 17 of 25 Hound fact questions instead of 12, and 140 of 262
  Shadow Slave questions instead of 110; hand-graded answers 16.8 → 20.5 of 30, fewer wrong.
  170-word chunks returned as 12 passages retrieved as well but answered worse (fragments).
  Live after re-ingesting: Hound 16 of 25, Shadow Slave 140 of 262. `WINDOW_SIZE` must stay
  within 256 tokens; changing either size means re-ingesting. Collections stored before
  windows still work (each chunk counts as one window). `chunk_text` and `split_windows` must
  lose nothing (`_chapter_text` and search rebuild chunks from windows; summaries are written
  from that): a merge bug once dropped text only when a chunk's last window was under 50
  characters, and `chunk_text` dropped chapter endings under 50 characters as "noise" (13
  Shadow Slave chapters, e.g. 331's "…The Spire Messenger was dead."), so test every length.
- Never pipe `scripts/start_vllm.sh` into `head` or similar: the closed pipe kills the script
  before `docker compose up` runs, and the model silently never starts.
- **Evaluation scores in code, not with an LLM judge.** Mistral Nemo graded "not revealed" as
  correct and passed invented answers. Fact answers use `key_terms`; leaks use names first
  mentioned after the reader's chapter; reveal patterns only flag answers for review (they
  overfit when written against graded answers). Check any scoring change with
  `run_eval.py --rejudge <results> --labels eval/labels/hound.json`.
- **Judge search on reworded and real questions** (`eval/run_search.py`: no model, 30 s; it asks the
  gateway's `/passages`, which finds evidence as `/query` does). Questions drafted from a passage
  repeat its words, and asking at the chapter that holds the answer is the easiest place.
  Measured on 2026-12-22, vectors with 5 passages against vectors and words with 20: Shadow Slave
  from chapter 1291, 42 → 76 of 100 generated questions, 33 → 53 reworded, and for the 13
  questions the reader really asked 24% → 60% of the parts needed (all of them for 1 → 4); the
  Hound reworded 12 → 26 of 30. What did not help: a small reranker (ms-marco-MiniLM-L6-v2, over
  the best 30 of each search) was level with plain merging or behind it at every depth, though on
  a first 40 questions it had looked good; keywords alone lose on reworded questions (18% against
  33% in the top 5); weighting rare words more in PostgreSQL did worse than plain `ts_rank`, which
  is level with BM25 once merged. `--compare` counts gains and losses against an earlier run. Sets: `hound.search.jsonl` (30 questions and the same reworded),
  `shadow-slave.search.jsonl` (local, it quotes the book: 100, the same reworded, and 13 from the
  July search history with 40 parts; rewording and quotes by Claude). CI runs the Hound's in the
  composed stack against `FOUND_AT_LEAST` in `tests/test_integration.py`: raise it when search
  improves.
- **20 passages answer better than 5** (Ministral, 2026-12-22, `eval/results/passages-5-or-20-
  20261222.json`). Graded by Claude with the number hidden: the Hound's 30 questions 23.0 → 26.5
  right, reworded 13.0 → 23.5 (+35 points, 95% 22 to 50; none worse); of the 13 questions really
  asked, better on 9 and worse on 1. Told about a made-up person it said it couldn't find them 25
  of 30 times (14). 3.6 s instead of 2.6. Of 21 answers to spoiler questions, read in full, one
  hinted at a later plot point: at chapter 5 it had Holmes suggest the hound was "a real animal,
  perhaps a specially trained" one, which is the model's memory, not the text (2 such with 5).
  Still weak: a question that assumes something that never happened gets it invented (both answers
  to "what terror were they summoning" did), and who is absent is guessed from the passages at
  hand. Key terms passed 2 wrong answers of 16 read.
- **No name leak is not no spoiler.** The name check found 7 of the 21 labelled leaks, and
  only 1 of the 13 in the app's own answers: the rest give away plot points about what the
  reader already knows. In the three 2026-10-10 runs the model, from memory, called
  Stapleton "Rodger" 3 times and told a chapter-5 reader the hound is a real animal in 3 of
  3. So answers say LEAK or NONE FOUND (NOT CHECKED without `--source`, never SAFE), and no
  run is spoiler-free on its name count: `to_read` lists the answers to read at least
  (spoiler questions, flagged ones and a random sample of the rest, since a leak can sit in
  an answer nothing flagged, as the three "Rodger" ones did in fact questions). Recap items
  (`category: recap`, with an `endpoint`) are the only ones that reach the summaries route,
  /summarize and /catch-me-up: the "recent" category means the answer is in the reader's
  latest chapter, and none of those questions is phrased as a recap. They are scored on
  route and range (`routed`) and on terms of the range the recap mentions.
- The answer prompt says "couldn't find it in the chapters the reader has read", never "the
  story has not revealed that yet": that was false whenever retrieval missed, and "yet" hints
  that a reveal is coming.
- Map-reduce over many chapters with Nemo has poor precision: it reports "relevant" notes for
  every block, then merges them into confident lists. Search first, then read what was found.
- **The answering model was chosen by measurement** (2026-11-10 and 11-18; Hound set, 3 runs
  each, and the 262 Shadow Slave questions). Ministral-3-8B-Instruct-2512 replaced Mistral Nemo
  12B: 52 of 75 fact answers right and 11 wrong (Nemo 50 and 17), said it couldn't find a
  made-up person 16 of 30 times (Nemo 0), recaps 38 of 45 terms (39), 106 words (111), median
  2.6 s (5.3), and about 3 plot leaks in the answers read (Nemo 10, from memory: "Rodger",
  "the hound is a real animal"). Behind: recent-events questions 7 of 15 (10; two of Nemo's
  came from naming "Rodger Baskerville" from memory) and Shadow Slave groundedness 66% (78%).
  Compared under Nemo's prompt, Qwen3-4B and Ministral-3-3B trailed Ministral-3-8B on recent
  questions (6 and 7 of 15, against 9) and recaps (38 and 40 of 45, against 43). Under that
  prompt Ministral-3-8B wrote 225 words, mostly about the passages ("In Passage 1...") and in
  Markdown, which the app shows as asterisks: hence `_ANSWER_RULE` and `_plain_text`.
- **Ministral writes worse chapter summaries than Nemo; the stored ones are Nemo's.** Graded
  sentence by sentence against the chapters (`eval/labels/summary-grades-2026-12-11.json`,
  graded by Claude, local because it quotes Shadow Slave): Nemo's stored summaries are wrong in 5 of 25 Shadow Slave chapters and 3
  of 5 Hound chapters, mostly crediting an act or a remark to the wrong person or turning a
  statement around. Ministral's, one call per chapter with a "who did what exactly as the
  text does" prompt: 9 of 25 and 5 of 5, quoting dialogue at length (Hound: 17 wrong sentences
  against Nemo's 7; split in halves as today, 13). That change is reverted, and the summary
  worker is stopped until summaries have a writer that measures as well as Nemo (`docker
  compose up -d` starts it again: stop it after). MiniCheck
  cannot score summaries: it flagged 6 of 15 wrong sentences and 76 of 197 right ones, and
  scored the wrong-person errors 0.94-0.98 (every name in them is in the chapter). Stored
  summaries record their model.
- **A restarted model repeats its answers.** vLLM seeds its sampler at startup, so the n-th
  eval run after a restart reproduces the n-th run of the last session (29-30 of 47 answers
  word for word) until a request differs; runs within one session never repeat. Runs from
  two sessions with the same prompts are not independent samples.
- **Patterns on answers need straight quotes.** Ministral writes "couldn't" with a curly
  apostrophe; `DECLINES` and `FLAGS_UNKNOWN` only matched Nemo's straight one, so its declines
  and its "can't find" answers went uncounted until `straight_quotes` (2026-11-18).
- **Citations and claim checking were measured, not adopted.** With `ANSWER_CITATIONS=1`
  (Nemo, Hound x3): answers 111 -> 65 words, plot leaks read 10 -> 6, same accuracy, but only
  43% of claims cited a passage and 7 cited passages that do not exist. MiniCheck as a filter
  (drop sentences their passages do not support) caught 18 of 26 leaking sentences only by
  dropping half of all sentences; it scores first-person narration low and passes guesses.
  It stays as an evaluation measure (`run_eval.py --groundedness`).

## Roadmap

Next, in order: the vectors into PostgreSQL beside the passages, and ChromaDB retired; a
question planner that splits multi-part questions and searches each part (the questions really
asked have three parts on average); an unknown-person check from `book_words` (asked about someone who never
appears, the app does not say so 14 of 30 times); recaps over 60 chapters from summaries of
summaries, with a test that they fit their token cap; the character graph through
schema-constrained extraction; streaming responses and tracing. The detailed plan is
`ROADMAP.md`, local and gitignored; the research behind it is
`handoff/2026-10-30-claude-pipeline-redesign-research.md`.

`AGENTS.md` points other coding agents (Codex) to this file and repeats its hard rules; keep
the two in step. Notes between agents (audits, specs, replies) live in `handoff/`, local and
gitignored; Codex's sessions are also readable in `~/.codex/sessions/`.

**Keep this file updated as work progresses** so a fresh session can resume from here.
