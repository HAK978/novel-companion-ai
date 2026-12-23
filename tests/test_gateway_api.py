"""Gateway orchestration, with the downstream services and database stubbed.

The gateway holds the logic worth testing: which chapter it forwards to
retrieval, how it labels context before handing it to the model, and whether
flags survive the hop to the ingestion service.
"""

import pytest
from fastapi.testclient import TestClient


class FakeResult:
    def __init__(self, row=None):
        self._row = row

    def fetchone(self):
        return self._row

    def fetchall(self):
        return []

    def scalar(self):
        return self._row[0] if self._row else None


class FakeConnection:
    def __init__(self, statements, row=None):
        self._statements = statements
        self._row = row

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, statement, params=None):
        self._statements.append({"sql": str(statement), "params": params})
        return FakeResult(self._row)

    def commit(self):
        pass


class FakeEngine:
    """Records SQL instead of touching PostgreSQL."""

    def __init__(self, row=None):
        self.statements = []
        self._row = row

    def connect(self):
        return FakeConnection(self.statements, self._row)


SEARCH_HIT = {
    "results": [
        {
            "text": "Sunny stepped through the gate.",
            "chapter_number": 1281,
            "chapter_title": "Leaving the Dark Island",
            "relevance_score": 0.91,
        }
    ]
}
GENERATED = {"answer": "He stepped through the gate.", "model_used": "test-model"}


@pytest.fixture
def client(gateway_main):
    return TestClient(gateway_main.app)


@pytest.fixture
def wire(gateway_main, monkeypatch, fake_async_client):
    """Patch downstream HTTP and the database; return recorded calls."""

    def _wire(routes, row=None):
        # the spoiler check withholds nothing unless a test says otherwise
        factory, calls = fake_async_client({
            "/withhold-unread-names": lambda p: {"text": p["text"], "withheld": 0}, **routes})
        monkeypatch.setattr(gateway_main.httpx, "AsyncClient", factory)
        engine = FakeEngine(row)
        monkeypatch.setattr(gateway_main, "engine", engine)
        return calls, engine

    return _wire


def test_query_returns_empty_when_retrieval_finds_nothing(client, wire):
    wire({"/search": {"results": []}})

    body = client.post(
        "/query", json={"query": "who?", "novel_id": 1, "current_chapter": 10}
    ).json()

    assert body["answer"] is None
    assert body["sources"] == []


def test_query_forwards_reading_progress_to_retrieval(client, wire):
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    client.post("/query", json={"query": "who?", "novel_id": 3, "current_chapter": 500})

    search = next(c for c in calls if "/search" in c["url"])
    assert search["payload"]["current_chapter"] == 500


def test_query_searches_only_its_novel(client, wire):
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    client.post("/query", json={"query": "who?", "novel_id": 3, "current_chapter": 500})

    search = next(c for c in calls if "/search" in c["url"])
    assert search["payload"]["novel_id"] == 3


def test_query_labels_context_with_chapter_numbers(client, wire):
    # Unlabelled context lets the model merge passages from distant arcs into
    # one narrative, which is how cross-arc answers happen.
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    client.post("/query", json={"query": "Where did Sunny go?", "novel_id": 3, "current_chapter": 1291})

    generate = next(c for c in calls if "/generate" in c["url"])
    chunk = generate["payload"]["context_chunks"][0]
    assert chunk.startswith("[Chapter 1281: Leaving the Dark Island]")
    assert "Sunny stepped through the gate." in chunk


def test_query_returns_answer_and_sources(client, wire):
    wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    body = client.post(
        "/query", json={"query": "Where did Sunny go?", "novel_id": 3, "current_chapter": 1291}
    ).json()

    assert body["answer"] == "He stepped through the gate."
    assert body["model_used"] == "test-model"
    assert body["sources"][0]["chapter_number"] == 1281
    assert body["source"] == "passages"


def test_query_is_recorded_in_search_history(client, wire):
    _, engine = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    client.post("/query", json={"query": "Where did Sunny go?", "novel_id": 3, "current_chapter": 1291})

    assert any("search_history" in s["sql"] for s in engine.statements)


def test_ingest_from_source_defaults_extraction_off(client, wire):
    # Entity extraction costs ~20s per chapter; bulk ingestion must not opt in
    # by accident.
    calls, _ = wire({"/ingest/from-source": {"task_id": "abc", "status": "queued"}})

    client.post(
        "/ingest/from-source",
        json={"novel_id": 1, "source_type": "local_json", "source_path": "/tmp/x"},
    )

    assert calls[0]["payload"]["extract_entities"] is False


def test_ingest_from_source_forwards_extraction_flag(client, wire):
    calls, _ = wire({"/ingest/from-source": {"task_id": "abc", "status": "queued"}})

    client.post(
        "/ingest/from-source",
        json={
            "novel_id": 1,
            "source_type": "local_json",
            "source_path": "/tmp/x",
            "extract_entities": True,
        },
    )

    assert calls[0]["payload"]["extract_entities"] is True


def test_health_reports_unreachable_services_without_failing(client, gateway_main, monkeypatch):
    class Broken:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, **kwargs):
            raise RuntimeError("connection refused")

    monkeypatch.setattr(gateway_main.httpx, "AsyncClient", lambda *a, **k: Broken())
    monkeypatch.setattr(gateway_main, "engine", FakeEngine())

    body = client.get("/health").json()

    assert body["services"]["retrieval"]["status"] == "unreachable"


# --- regression tests for an audit round ---
#
# Each of these reproduces a specific defect found by review: summaries reaching
# past the requested range, a cache key that collided across novels, and failed
# generations being stored and served as if they were content.


from conftest import FakeResponse  # noqa: E402

SUMMARY_REQUEST = {
    "novel_id": 3,
    "start_chapter": 100,
    "end_chapter": 120,
    "current_chapter": 200,
}


def test_summary_does_not_retrieve_past_the_requested_range(client, wire):
    # Reading position was used as the ceiling, so a summary of 100-120 pulled
    # in chapters up to 200.
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    client.post("/summarize", json=SUMMARY_REQUEST)

    search = next(c for c in calls if "/search" in c["url"])
    assert search["payload"]["current_chapter"] == 120
    assert search["payload"]["min_chapter"] == 100


def test_summary_clamps_the_range_to_reading_progress(client, wire):
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    body = client.post(
        "/summarize",
        json={"novel_id": 3, "start_chapter": 100, "end_chapter": 500, "current_chapter": 150},
    ).json()

    search = next(c for c in calls if "/search" in c["url"])
    assert search["payload"]["current_chapter"] == 150
    assert body["end_chapter"] == 150


def test_summary_refuses_a_range_entirely_unread(client, wire):
    calls, _ = wire({})

    body = client.post(
        "/summarize",
        json={"novel_id": 3, "start_chapter": 400, "end_chapter": 500, "current_chapter": 100},
    ).json()

    assert "error" in body
    assert calls == []  # nothing was retrieved or generated


def test_summary_cache_is_keyed_by_novel(client, wire):
    # Keying on the chapter range alone let one novel's summary overwrite
    # another's for the same range.
    _, engine = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    client.post("/summarize", json=SUMMARY_REQUEST)

    insert = next(s for s in engine.statements if "INSERT INTO range_summaries" in s["sql"])
    assert "ON CONFLICT (novel_id, start_chapter, end_chapter)" in insert["sql"]
    assert insert["params"]["nid"] == 3


def test_summary_cache_lookup_is_scoped_to_novel_and_clamped_range(client, wire):
    _, engine = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    client.post("/summarize", json=SUMMARY_REQUEST)

    select = next(s for s in engine.statements if "SELECT summary FROM range_summaries" in s["sql"])
    assert select["params"] == {"nid": 3, "s": 100, "e": 120}


def test_cached_summary_skips_the_services(client, wire):
    calls, _ = wire({}, row=("a cached summary",))

    body = client.post("/summarize", json=SUMMARY_REQUEST).json()

    assert body["cached"] is True
    assert body["summary"] == "a cached summary"
    assert calls == []


def test_failed_generation_is_not_cached_as_a_summary(client, wire):
    # Generation used to return "Error: ..." as ordinary text, which was then
    # stored and served forever as the summary for that range.
    _, engine = wire({"/search": SEARCH_HIT, "/generate": FakeResponse({"detail": "boom"}, 502)})

    response = client.post("/summarize", json=SUMMARY_REQUEST)

    assert response.status_code == 502
    assert not any("INSERT INTO range_summaries" in s["sql"] for s in engine.statements)


def test_query_surfaces_generation_failure(client, wire):
    wire({"/search": SEARCH_HIT, "/generate": FakeResponse({"detail": "boom"}, 502)})

    response = client.post(
        "/query", json={"query": "Where did Sunny go?", "novel_id": 3, "current_chapter": 500}
    )

    assert response.status_code == 502


# --- creating novels, and reading position on character endpoints ---


def test_new_novel_clears_a_leftover_collection_before_it_exists(client, wire):
    # A database reset that kept the vector store would otherwise hand the new novel the
    # old novel's chunks under the same collection name
    calls, engine = wire({"/delete-collection": {"status": "deleted"}},
                         row=(7, "New Novel", "now"))

    body = client.post("/novels", json={"title": "New Novel"}).json()

    assert body["id"] == 7
    assert calls[0]["payload"] == {"novel_id": 7}
    statements = [s["sql"] for s in engine.statements]
    assert "nextval" in statements[0]
    assert "INSERT INTO novels" in statements[1]


def test_new_novel_is_not_created_when_its_collection_cannot_be_checked(
    client, gateway_main, monkeypatch
):
    class Unreachable:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, **kwargs):
            raise gateway_main.httpx.ConnectError("connection refused")

    monkeypatch.setattr(gateway_main.httpx, "AsyncClient", lambda *a, **k: Unreachable())
    engine = FakeEngine(row=(7,))
    monkeypatch.setattr(gateway_main, "engine", engine)

    response = client.post("/novels", json={"title": "New Novel"})

    assert response.status_code == 503
    assert not any("INSERT INTO novels" in s["sql"] for s in engine.statements)


@pytest.mark.parametrize("path", ["/characters/list", "/characters/Elena"])
def test_character_endpoints_require_reading_position(client, path):
    # it defaulted to 9999, so a forgotten parameter returned the whole graph
    assert client.get(path, params={"novel_id": 1}).status_code == 422


def test_cors_allows_the_frontend(client):
    response = client.options("/novels", headers={
        "Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"})

    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_cors_rejects_other_sites(client):
    # it allowed any origin, with credentials
    response = client.options("/novels", headers={
        "Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})

    assert "access-control-allow-origin" not in response.headers


def test_query_tells_generation_where_the_reader_is(client, wire):
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    client.post("/query", json={"query": "q", "novel_id": 3, "current_chapter": 500})

    generate = next(c for c in calls if "/generate" in c["url"])
    assert generate["payload"]["current_chapter"] == 500


def test_summary_tells_generation_its_clamped_end(client, wire):
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    client.post("/summarize", json=SUMMARY_REQUEST)  # range 100-120, reader at 200

    generate = next(c for c in calls if "/generate" in c["url"])
    assert generate["payload"]["current_chapter"] == 120


def test_health_checks_services_concurrently(client, gateway_main, monkeypatch):
    # sequential checks let one slow service push this past the container's health probe
    import asyncio
    import time

    class Slow:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, **kwargs):
            await asyncio.sleep(0.5)
            return type("R", (), {"json": lambda self: {"status": "ok"}})()

    monkeypatch.setattr(gateway_main.httpx, "AsyncClient", lambda *a, **k: Slow())
    monkeypatch.setattr(gateway_main, "engine", FakeEngine())

    started = time.perf_counter()
    body = client.get("/health").json()

    assert time.perf_counter() - started < 1.0  # three 0.5 s checks, run together
    assert all(body["services"][s]["status"] == "ok" for s in ("ingestion", "retrieval", "generation"))


def test_progress_keeps_summaries_ahead_of_the_reader(client, gateway_main, monkeypatch):
    monkeypatch.setattr(gateway_main, "engine", FakeEngine())
    sent = []
    monkeypatch.setattr(gateway_main.httpx, "post",
                        lambda url, json=None, timeout=None: sent.append((url, json)))

    client.post("/progress", json={"novel_id": 3, "current_chapter": 1291})

    assert sent == [(f"{gateway_main.INGESTION_SERVICE_URL}/summaries",
                     {"novel_id": 3, "reader_chapter": 1291})]


def test_progress_is_saved_even_when_ingestion_is_down(client, gateway_main, monkeypatch):
    engine = FakeEngine()
    monkeypatch.setattr(gateway_main, "engine", engine)

    def refuse(*args, **kwargs):
        raise gateway_main.httpx.ConnectError("connection refused")

    monkeypatch.setattr(gateway_main.httpx, "post", refuse)

    resp = client.post("/progress", json={"novel_id": 3, "current_chapter": 1291})

    assert resp.status_code == 200
    assert any("INSERT INTO reading_progress" in s["sql"] for s in engine.statements)


# --- names the reader has not reached ---
# Passages come only from chapters the reader has read, but the model may know the book: at
# chapter 14 of the Hound it called Stapleton's wife "Beryl Garcia", a name first used in
# chapter 15. Retrieval takes such names out (/withhold-unread-names).

LEAKY = {"answer": "She is his wife, Beryl Garcia.", "model_used": "test-model"}


def withholding(cleaned):
    return {"text": cleaned, "withheld": 1}


def ask(client, query="Who was tied up?", chapter=14):
    return client.post("/query", json={"query": query, "novel_id": 3, "current_chapter": chapter})


def test_an_answer_naming_no_one_unread_is_returned_as_written(client, wire):
    wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    body = ask(client).json()

    assert body["answer"] == GENERATED["answer"]
    assert body["spoiler_check"] == "clean"


def test_names_the_reader_has_not_reached_are_taken_out(client, wire):
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": LEAKY,
                     "/withhold-unread-names": withholding("She is his wife, Beryl.")})

    body = ask(client).json()

    assert body["answer"] == "She is his wife, Beryl."
    assert body["spoiler_check"] == "withheld"
    assert sum("/generate" in c["url"] for c in calls) == 1  # no second model call


def test_an_answer_with_nothing_left_says_it_could_not_find_it(client, wire, gateway_main):
    wire({"/search": SEARCH_HIT, "/generate": LEAKY, "/withhold-unread-names": withholding("")})

    assert ask(client).json()["answer"] == gateway_main.NOTHING_LEFT


def test_the_check_knows_the_reader_and_their_own_words(client, wire):
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    ask(client, query="Who is Garcia?", chapter=14)

    check = next(c for c in calls if "/withhold-unread-names" in c["url"])["payload"]
    assert (check["novel_id"], check["current_chapter"]) == (3, 14)
    assert check["text"] == GENERATED["answer"]
    assert "Garcia" in check["ignore"]


def test_a_failed_check_is_an_error_not_an_unchecked_answer(client, wire):
    wire({"/search": SEARCH_HIT, "/generate": GENERATED,
          "/withhold-unread-names": FakeResponse({"detail": "down"}, 500)})

    assert ask(client).status_code == 502


def test_summaries_are_checked_before_they_are_cached(client, wire):
    _, engine = wire({"/search": SEARCH_HIT, "/generate": LEAKY,
                      "/withhold-unread-names": withholding("She is his wife, Beryl.")})

    body = client.post("/summarize", json={"novel_id": 3, "start_chapter": 10,
                                           "end_chapter": 14, "current_chapter": 14}).json()

    cached = next(s for s in engine.statements if "INSERT INTO range_summaries" in s["sql"])
    assert body["summary"] == cached["params"]["sum"]
    assert body["summary"].startswith("She is his wife, Beryl.")


def test_a_recap_reads_every_chapters_summary_when_all_exist(client, wire, gateway_main,
                                                            monkeypatch):
    # ten search hits covered a few moments of a range; the stored summaries cover all of it
    calls, _ = wire({"/generate": GENERATED})
    monkeypatch.setattr(gateway_main, "_chapter_summaries", lambda novel_id, s, e: [
        (n, f"Chapter {n}", f"Summary {n}.") for n in range(s, e + 1)])

    body = client.post("/summarize", json={"novel_id": 3, "start_chapter": 10,
                                           "end_chapter": 12, "current_chapter": 12}).json()

    generate = next(c for c in calls if "/generate" in c["url"])
    assert generate["payload"]["context_chunks"] == [
        f"[Chapter {n}: Chapter {n}]\nSummary {n}." for n in (10, 11, 12)]
    assert not any("/search" in c["url"] for c in calls)
    assert body["source"] == "chapter summaries"


@pytest.mark.parametrize("question,scope,recap", [
    # the audit's examples, at chapter 1291: one keyword used to pick both scope and evidence
    ("What has happened so far?", (1, 1291), True),
    ("How many steps of Shadow Dance has Sunny mastered so far, and how did he reach each one?",
     (1, 1291), False),
    ("What happened in the last 100 chapters?", (1192, 1291), True),
    ("What happened in the last couple of chapters?", (1290, 1291), True),
    ("Why did Sunny change his mind recently?", (1282, 1291), False),
    ("What happened in the last few chapters?", (1289, 1291), True),
    ("What happened in the last chapter?", (1291, 1291), True),
    ("Summarize the last 5 chapters", (1287, 1291), True),
    ("Catch me up", None, True),
    ("What happened recently with Nephis?", (1282, 1291), False),
    ("What happened in chapter 12?", (12, 12), True),
    ("Who did Sunny meet in ch. 12?", (12, 12), False),
    ("Tell me about chapter 12", (12, 12), False),
    # the word before a chapter says how it limits the question: all of these meant chapter 20
    ("What do we know about Nephis up to chapter 20?", (1, 20), False),
    ("Recap everything before chapter 20", (1, 19), True),
    ("How has Nephis changed since chapter 20?", (20, 1291), False),
    ("What happened after chapter 20?", (21, 1291), True),
    ("What did they do from chapter 992 to chapter 1291?", (992, 1291), False),
    ("Who is with them around chapter 1231?", (1221, 1241), False),
    ("Who is with them around chapter 5?", (1, 15), False),
    ("What happened before chapter 1?", (1, 1), True),
    # several mentions, as in a question really asked
    ("In the sea he fell into around chapter 1231, what has he found up to chapter 1290?",
     (1221, 1290), False),
    # a summary of something is not a recap of the last chapters
    ("Summarize what we know about Nephis", None, False),
    ("Summarize the Forgotten Shore arc", None, False),
    ("Give me a quick summary of the story so far", (1, 1291), True),
    ("Who did Sunny fight in chapters 3 to 5?", (3, 5), False),
    ("Who is Nephis?", None, False),
    ("What happened at the Dark City?", None, False),
])
def test_questions_say_which_chapters_they_are_about_and_whether_they_want_a_recap(
        gateway_main, question, scope, recap):
    found = gateway_main._question_scope(question, 1291)
    assert (found and found[:2]) == scope
    assert gateway_main._is_recap(question) == recap


@pytest.mark.parametrize("question,limit", [
    ("As of chapter 3, who is Alice?", 3),
    ("Who is Alice, up to chapter 30?", 30),
    ("Who did Alice meet in chapter 3?", 100),  # about chapter 3, with what is known by now
    ("Who is Alice as of chapter 500?", 100),
])
def test_a_question_about_how_things_stood_is_answered_from_then(client, wire, question, limit):
    # the search stopped at chapter 3, while the model and the name check were told the
    # reader's chapter: a name first met in chapter 70 could be in the answer
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    client.post("/query", json={"query": question, "novel_id": 3, "current_chapter": 100})

    told = {c["url"].rsplit("/", 1)[1]: c["payload"]["current_chapter"] for c in calls}
    assert told["generate"] == told["withhold-unread-names"] == limit
    assert told["search"] <= limit


def test_only_the_passages_that_fit_reach_the_model(client, wire, gateway_main):
    long = [{"text": "x" * 20_000, "chapter_number": n, "chapter_title": "", "relevance_score": 0.1}
            for n in (9, 8, 7)]  # best first
    calls, _ = wire({"/search": {"results": long}, "/generate": GENERATED})

    body = client.post("/query", json={"query": "Who?", "novel_id": 3, "current_chapter": 10}).json()

    given = next(c for c in calls if "/generate" in c["url"])["payload"]["context_chunks"]
    assert [s["chapter_number"] for s in body["sources"]] == [9, 8] and len(given) == 2
    assert sum(map(len, given)) < gateway_main.PASSAGE_CHARACTERS


def summaries_of_every_chapter(novel_id, start, end):
    return [(n, f"Chapter {n}", f"Summary {n}.") for n in range(start, end + 1)]


def test_a_specific_question_searches_the_book_within_its_chapters(client, wire, gateway_main,
                                                                  monkeypatch):
    # answered from summaries, which get who-did-what wrong about 1 time in 5
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": GENERATED})
    monkeypatch.setattr(gateway_main, "_chapter_summaries",
                        lambda *args: pytest.fail("a specific question read summaries"))

    body = client.post("/query", json={"query": "Why did Sunny change his mind recently?",
                                       "novel_id": 3, "current_chapter": 1291}).json()

    search = next(c for c in calls if "/search" in c["url"])["payload"]
    assert (search["min_chapter"], search["current_chapter"]) == (1282, 1291)
    assert (body["scope"], body["source"]) == ([1282, 1291], "passages")


def test_a_recap_wider_than_one_call_says_what_it_covers(client, wire, gateway_main, monkeypatch):
    # "the last 100 chapters" quietly became the last 60
    wire({"/generate": GENERATED})
    monkeypatch.setattr(gateway_main, "_chapter_summaries", summaries_of_every_chapter)

    body = client.post("/query", json={"query": "What happened in the last 100 chapters?",
                                       "novel_id": 3, "current_chapter": 1291}).json()

    assert body["scope"] == [1192, 1291]
    assert [s["chapter_number"] for s in body["sources"]] == list(range(1232, 1292))
    assert "covers chapters 1232\u20131291" in body["answer"]


def test_a_recap_without_summaries_still_searches_only_its_chapters(client, wire):
    # without summaries the search used to cover every chapter read, and call it recent
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    body = client.post("/query", json={"query": "What happened in the last 3 chapters?",
                                       "novel_id": 3, "current_chapter": 100}).json()

    search = next(c for c in calls if "/search" in c["url"])["payload"]
    assert (search["min_chapter"], search["current_chapter"]) == (98, 100)
    assert "not ready yet" in body["answer"]


@pytest.mark.parametrize("chapter,read", [(1291, (1282, 1291)), (4, (1, 4))])
def test_a_recap_that_names_no_chapters_covers_the_last_ten(client, wire, gateway_main, monkeypatch,
                                                            chapter, read):
    wire({"/generate": GENERATED})
    monkeypatch.setattr(gateway_main, "_chapter_summaries", summaries_of_every_chapter)

    body = client.post("/query", json={"query": "Catch me up", "novel_id": 3,
                                       "current_chapter": chapter}).json()

    assert [s["chapter_number"] for s in body["sources"]] == list(range(read[0], read[1] + 1))


def test_the_chapter_just_read_can_be_asked_about(client, wire):
    wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    body = client.post("/query", json={"query": "Who did Sunny meet in chapter 1291?", "novel_id": 3,
                                       "current_chapter": 1291}).json()

    assert body["answer"] == GENERATED["answer"]


def test_a_chapter_not_reached_is_refused_before_any_search(client, wire):
    calls, _ = wire({})

    body = client.post("/query", json={"query": "What happens in chapter 1300?",
                                       "novel_id": 3, "current_chapter": 1291}).json()

    assert body["answer"] == "You haven't reached chapter 1300 yet."
    assert calls == []


@pytest.mark.parametrize("question", ["Who is Nephis?", "What happened in the last 3 chapters?",
                                      "Who did Sunny fight in chapters 3 to 5?"])
def test_passages_are_the_ones_an_answer_is_given(client, wire, gateway_main, monkeypatch, question):
    # search is measured through /passages, so it must find what /query answers from
    monkeypatch.setattr(gateway_main, "_chapter_summaries", summaries_of_every_chapter)
    request = {"query": question, "novel_id": 3, "current_chapter": 1291}
    calls, _ = wire({"/search": SEARCH_HIT, "/generate": GENERATED})

    found = client.post("/passages", json=request).json()
    assert not any("/generate" in c["url"] for c in calls)
    answered = client.post("/query", json=request).json()

    assert (found["passages"], found["source"], found["scope"]) == (
        answered["sources"], answered["source"], answered["scope"])
    searches = [c["payload"] for c in calls if "/search" in c["url"]]
    assert searches[:len(searches) // 2] == searches[len(searches) // 2:]


def test_passages_past_the_reader_are_none(client, wire):
    calls, _ = wire({})

    body = client.post("/passages", json={"query": "What happens in chapter 1300?", "novel_id": 3,
                                          "current_chapter": 1291}).json()

    assert body == {"passages": [], "source": "passages", "scope": [1300, 1291]}
    assert calls == []


def test_a_failed_search_is_an_error_not_an_empty_answer(client, wire):
    wire({"/search": FakeResponse({"detail": "down"}, status_code=500)})

    resp = client.post("/query", json={"query": "Who is Nephis?", "novel_id": 3,
                                       "current_chapter": 1291})

    assert resp.status_code == 502


def test_a_range_recap_wider_than_one_call_says_what_it_covers(client, wire, gateway_main,
                                                              monkeypatch):
    wire({"/generate": GENERATED})
    monkeypatch.setattr(gateway_main, "_chapter_summaries", summaries_of_every_chapter)

    body = client.post("/summarize", json={"novel_id": 3, "start_chapter": 1,
                                           "end_chapter": 300, "current_chapter": 300}).json()

    assert body["covered"] == [241, 300]
    assert "covers chapters 241\u2013300" in body["summary"]


def test_recent_events_are_answered_from_chapter_summaries(client, wire, gateway_main,
                                                          monkeypatch):
    # search has no sense of time: at chapter 1291 it offered chapters 527 and 398 as recent
    calls, _ = wire({"/generate": GENERATED})
    monkeypatch.setattr(gateway_main, "_chapter_summaries", lambda novel_id, s, e: [
        (n, f"Chapter {n}", f"Summary {n}.") for n in range(s, e + 1)])

    body = client.post("/query", json={"query": "What happened in the last 3 chapters?",
                                       "novel_id": 3, "current_chapter": 1291}).json()

    assert not any("/search" in c["url"] for c in calls)
    assert [s["chapter_number"] for s in body["sources"]] == [1289, 1290, 1291]
    assert body["source"] == "chapter summaries"


def without_underworld(payload):
    """A spoiler check that takes out "the Underworld", first in the book after the reader's
    chapter."""
    text = payload["text"]
    if "Underworld" in text:
        return {"text": text.replace(" Sunny explores the Underworld.", ""), "withheld": 1}
    return {"text": text, "withheld": 0}


def stored_summaries(n_from, n_to):
    return lambda novel_id, s, e: [(n, f"Chapter {n}", f"Summary {n}." + (
        " Sunny explores the Underworld." if n == 33 else "")) for n in range(s, e + 1)]


def test_recap_sources_never_carry_what_the_reader_has_not_reached(client, wire, gateway_main,
                                                                 monkeypatch):
    # summaries were returned as sources unfiltered; only the answer was checked
    calls, _ = wire({"/generate": GENERATED, "/withhold-unread-names": without_underworld})
    monkeypatch.setattr(gateway_main, "_chapter_summaries", stored_summaries(31, 35))

    body = client.post("/query", json={"query": "What happened in the last 5 chapters?",
                                       "novel_id": 3, "current_chapter": 35}).json()

    generate = next(c for c in calls if "/generate" in c["url"])
    assert not any("Underworld" in chunk for chunk in generate["payload"]["context_chunks"])
    assert not any("Underworld" in s["text"] for s in body["sources"])
    assert body["spoiler_check"] == "withheld"


def test_range_recaps_check_their_summaries_too(client, wire, gateway_main, monkeypatch):
    calls, _ = wire({"/generate": GENERATED, "/withhold-unread-names": without_underworld})
    monkeypatch.setattr(gateway_main, "_chapter_summaries", stored_summaries(31, 35))

    client.post("/summarize", json={"novel_id": 3, "start_chapter": 31, "end_chapter": 35,
                                    "current_chapter": 35})

    generate = next(c for c in calls if "/generate" in c["url"])
    assert not any("Underworld" in chunk for chunk in generate["payload"]["context_chunks"])


def test_an_uncached_recap_skips_the_cache_both_ways(client, wire):
    # evaluations grade what the current code writes, not an older cached recap
    _, engine = wire({"/search": SEARCH_HIT, "/generate": GENERATED}, row=("an old recap",))

    body = client.post("/summarize", json={"novel_id": 3, "start_chapter": 10,
                                           "end_chapter": 12, "current_chapter": 12,
                                           "use_cache": False}).json()

    assert body["summary"].startswith(GENERATED["answer"])
    assert not any("range_summaries" in s["sql"] for s in engine.statements)


def test_catch_me_up_can_skip_the_cache_and_says_what_it_read(client, wire):
    _, engine = wire({"/search": SEARCH_HIT, "/generate": GENERATED, "/characters": []},
                     row=(14,))

    body = client.post("/catch-me-up", json={"novel_id": 4, "use_cache": False}).json()

    assert body["summary"].startswith(GENERATED["answer"])
    assert "not ready yet" in body["summary"]  # from searched passages, and it says so
    assert body["source"] == "passages"
    assert not any("range_summaries" in s["sql"] for s in engine.statements)


def test_a_recap_asks_for_room_for_every_chapter(client, wire, gateway_main, monkeypatch):
    # one answer-sized limit cut an 11-chapter recap off before its last chapters
    calls, _ = wire({"/generate": GENERATED})
    monkeypatch.setattr(gateway_main, "_chapter_summaries", lambda novel_id, s, e: [
        (n, f"Chapter {n}", f"Summary {n}.") for n in range(s, e + 1)])

    client.post("/summarize", json={"novel_id": 4, "start_chapter": 4, "end_chapter": 14,
                                    "current_chapter": 14})

    generate = next(c for c in calls if "/generate" in c["url"])["payload"]
    assert generate["recap_words"] == 385
    assert generate["max_tokens"] == 1840
    assert gateway_main._recap_length(60) == (900, 3000)


def test_a_recap_asked_as_a_question_gets_a_recaps_room(client, wire, gateway_main, monkeypatch):
    # /query recaps used to go out as answers: an answer's rules and its 800-token cap
    calls, _ = wire({"/generate": GENERATED, "/search": SEARCH_HIT})
    monkeypatch.setattr(gateway_main, "_chapter_summaries", lambda novel_id, s, e: [
        (n, f"Chapter {n}", f"Summary {n}.") for n in range(s, e + 1)])

    client.post("/query", json={"query": "What happened in the last 3 chapters?", "novel_id": 4,
                                "current_chapter": 14})
    client.post("/query", json={"query": "Who is Selden?", "novel_id": 4, "current_chapter": 14})

    recap, answer = [c["payload"] for c in calls if "/generate" in c["url"]]
    assert (recap["recap_words"], recap["max_tokens"]) == gateway_main._recap_length(3)
    assert "recap_words" not in answer and "max_tokens" not in answer


@pytest.mark.parametrize("reply", [
    FakeResponse({"detail": "disk full"}, status_code=500),  # the deletion itself failed
    {"deleted": False},                                      # the old reply for any failure
])
def test_new_novel_is_not_created_when_a_leftover_collection_survives(client, wire, reply):
    # a reused id would otherwise inherit another novel's text
    _, engine = wire({"/delete-collection": reply}, row=(7, "New Novel", "now"))

    resp = client.post("/novels", json={"title": "New Novel"})

    assert resp.status_code == 503
    assert not any("INSERT INTO novels" in s["sql"] for s in engine.statements)



def test_a_failed_ingest_keeps_its_status(client, wire):
    # errors from the services used to arrive as 200s
    wire({"/ingest/from-source": FakeResponse({"detail": "no such path"}, status_code=422)})

    resp = client.post("/ingest/from-source", json={"novel_id": 4, "source_type": "epub",
                                                   "source_path": "/novels/missing.epub"})

    assert (resp.status_code, resp.json()) == (422, {"detail": "no such path"})


def test_catch_me_up_passes_on_a_failed_recap(client, wire):
    # it used to answer with an empty recap
    wire({"/search": {"results": []}}, row=(14,))

    body = client.post("/catch-me-up", json={"novel_id": 4, "use_cache": False}).json()

    assert body["error"] == "No content found for this chapter range"
    assert "summary" not in body
